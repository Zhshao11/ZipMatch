"""Single-image validity and exact area coverage on pixel-center grids."""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from ..identity import Coordinates


@dataclass(frozen=True)
class GridMetadata:
    image_hw: tuple[int,int]
    feature_hw: tuple[int,int]
    original_hw: tuple[int,int]
    crop_xy: tuple[int,int]
    crop_hw: tuple[int,int]
    resized_hw: tuple[int,int]
    padding_ltrb: tuple[int,int,int,int]
    convention: str = 'xy_zero_origin_pixel_centers_align_corners_false'

    def __post_init__(self):
        if any(len(v)!=2 or any(type(n)!=int or n<=0 for n in v) for v in
               [self.image_hw,self.feature_hw,self.original_hw,self.crop_hw,self.resized_hw]):
            raise ValueError('Grid sizes must be positive integer (H,W) pairs')
        if len(self.crop_xy)!=2 or len(self.padding_ltrb)!=4 or any(type(v)!=int for v in (*self.crop_xy,*self.padding_ltrb)) or min(*self.crop_xy,*self.padding_ltrb)<0:
            raise ValueError('Invalid crop/padding metadata')
        l,t,r,b=self.padding_ltrb;x,y=self.crop_xy
        if (self.resized_hw[0]+t+b,self.resized_hw[1]+l+r)!=self.image_hw:
            raise ValueError('Grid resize/padding does not match image size')
        if x+self.crop_hw[1]>self.original_hw[1] or y+self.crop_hw[0]>self.original_hw[0]:
            raise ValueError('Crop exceeds original image')
        if self.convention!='xy_zero_origin_pixel_centers_align_corners_false':
            raise ValueError('Unsupported pixel-center convention')

    @classmethod
    def native(cls,image_hw,feature_hw):
        return cls(tuple(image_hw),tuple(feature_hw),tuple(image_hw),(0,0),tuple(image_hw),tuple(image_hw),(0,0,0,0))

    @classmethod
    def from_coordinates(cls,c:Coordinates):
        return cls(c.image_hw,c.feature_hw,c.original_hw,c.crop_xy,c.crop_hw,c.resized_hw,c.padding_ltrb)

    @property
    def n(self):return math.prod(self.feature_hw)

    @property
    def stride_xy(self):return (self.image_hw[1]/self.feature_hw[1],self.image_hw[0]/self.feature_hw[0])

    def coordinates(self,mask):
        return Coordinates(self.original_hw,self.image_hw,self.feature_hw,self.crop_xy,self.crop_hw,
            self.resized_hw,self.padding_ltrb,mask)


@dataclass(frozen=True)
class ImageValidity:
    valid_mask: torch.Tensor  # BxH'xW', image validity only, NEVER pair visibility
    coverage: torch.Tensor  # BxH'xW', propagated interpolation coverage
    source: str
    grid: GridMetadata


@dataclass(frozen=True)
class GridValidity:
    valid_mask: torch.Tensor  # BxHg xWg
    coverage: torch.Tensor  # exact-area pixel-mask coverage, same shape
    metadata: GridMetadata
    rule: str
    threshold: float


def prepare_validity(image,provided_mask=None,*,crop_xy=(0,0),crop_hw=None,resized_hw=None,
                     padding_ltrb=(0,0,0,0),pixel_threshold=.999):
    """Only explicit validity/nodata mask + crop/resize/pad. No intensity/GT use.

    Caller applies the SAME crop/resize/pad to image content. Resizing coverage
    uses bilinear align_corners=False; pad coverage is zero. Original real range
    defaults valid, including zero/dark SAR pixels.
    """
    if image.ndim!=4 or not 0<=pixel_threshold<1:raise ValueError('Expected BxCxHxW and threshold in [0,1)')
    b,_,h,w=image.shape
    if provided_mask is None:mask=torch.ones(b,h,w,dtype=torch.bool,device=image.device)
    else:
        mask=provided_mask
        if mask.shape!=(b,h,w) or mask.dtype!=torch.bool or mask.device!=image.device:
            raise ValueError('Explicit image validity must be boolean BxHxW on image device')
    crop_hw=(h,w) if crop_hw is None else tuple(crop_hw)
    resized_hw=crop_hw if resized_hw is None else tuple(resized_hw)
    x,y=crop_xy;ch,cw=crop_hw;l,t,r,bot=padding_ltrb
    output_hw=(resized_hw[0]+t+bot,resized_hw[1]+l+r)
    meta=GridMetadata(output_hw,output_hw,(h,w),tuple(crop_xy),crop_hw,resized_hw,tuple(padding_ltrb))
    coverage=mask[:,y:y+ch,x:x+cw].float()
    if resized_hw!=crop_hw:
        coverage=F.interpolate(coverage[:,None],size=resized_hw,mode='bilinear',align_corners=False)[:,0]
    coverage=F.pad(coverage,(l,r,t,bot),value=0)
    return ImageValidity(coverage>pixel_threshold,coverage,
        'explicit_validity' if provided_mask is not None else 'original_extent_default_valid',meta)


def _area_weights(pixels,cells,device):
    # Intersections of input pixel areas [p,p+1) and grid bins [i*P/G,(i+1)*P/G).
    starts=torch.arange(cells,device=device,dtype=torch.float64)*pixels/cells
    ends=torch.arange(1,cells+1,device=device,dtype=torch.float64)*pixels/cells
    p=torch.arange(pixels,device=device,dtype=torch.float64)
    return (torch.minimum(ends[:,None],p[None]+1)-torch.maximum(starts[:,None],p[None])).clamp_min(0)/(pixels/cells)


def align_validity(pixel_mask,metadata:GridMetadata,*,rule='coverage_threshold',threshold=.999):
    """Exact area resampling, including non-divisible/non-square grids.

    threshold rule is strictly coverage > threshold (v2 >.999 at 256/32).
    'any' means coverage>0. No common-visibility or semantic inference occurs.
    """
    if pixel_mask.ndim!=3 or pixel_mask.shape[-2:]!=metadata.image_hw or pixel_mask.dtype!=torch.bool:
        raise ValueError('Grid alignment expects boolean BxHimage xWimage matching metadata')
    if rule not in ('coverage_threshold','any') or not math.isfinite(threshold) or not 0<=threshold<1:
        raise ValueError('Unknown coverage rule or threshold outside [0,1)')
    h,w=metadata.image_hw;gh,gw=metadata.feature_hw
    wy=_area_weights(h,gh,pixel_mask.device);wx=_area_weights(w,gw,pixel_mask.device)
    coverage=(wy@pixel_mask.double()@wx.T).clamp(0,1).float()
    valid=coverage>(threshold if rule=='coverage_threshold' else 0)
    return GridValidity(valid,coverage,metadata,rule,threshold)


def align_features(feature,source:GridMetadata,target:GridMetadata):
    """Bilinear pixel-center alignment within the SAME preprocessed image frame."""
    if feature.ndim!=4 or feature.shape[-2:]!=source.feature_hw or not feature.is_floating_point():
        raise ValueError('Feature adapter expects floating BxCxHsource xWsource')
    if any(getattr(source,k)!=getattr(target,k) for k in
           ['image_hw','original_hw','crop_xy','crop_hw','resized_hw','padding_ltrb','convention']):
        raise ValueError('Feature adapter image frames disagree; explicit transform required')
    if not bool(torch.isfinite(feature).all()):raise ValueError('Nonfinite semantic input feature')
    return feature if source.feature_hw==target.feature_hw else F.interpolate(feature,size=target.feature_hw,mode='bilinear',align_corners=False)
