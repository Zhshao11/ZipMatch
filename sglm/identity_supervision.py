"""Identity-only loss bridge using model.localize; NOT compressed supervision.

The frozen b0_loss remains unchanged. Reject non-identity layouts before labels
or the fixed-grid legacy CE helpers are used. GT is training-only here.
"""
import torch
import torch.nn.functional as F
from .identity import RepresentativeAssociations
from .t02.loss import correspondence_labels, coarse_ce


def _select(a,indices):
    return RepresentativeAssociations(a.batch_index,a.source_ids[indices],a.target_ids[indices],
        a.scores[indices],a.valid_mask[indices],a.association_ids[indices])


def require_native_identity(output):
    for rep in output['representations']:
        rep.require_identity()
        ref=rep.original_feature_reference
        if rep.budget!=1024 or ref.coarse_coordinates.feature_hw!=(32,32) or ref.coarse_coordinates.image_hw!=(256,256):
            raise NotImplementedError('Identity supervision bridge requires original 256/32x32 grids')
        ids=torch.arange(rep.budget,device=rep.representative_anchors.device)
        expected=ref.coarse_coordinates.feature_to_image(torch.stack([ids%32,ids//32],-1).float())
        if not torch.equal(rep.representative_anchors,expected[None].expand_as(rep.representative_anchors)):
            raise NotImplementedError('Legacy identity supervision requires original cell-center anchors')


def identity_interface_loss(model,output,batch,config,step):
    require_native_identity(output)
    forward=batch['A_forward'].float()
    labels,targets,positive=correspondence_labels(forward,batch['optical_valid_mask'],batch['sar_aug_valid_mask'])
    homogeneous=torch.eye(3,device=forward.device)[None].repeat(len(forward),1,1)
    homogeneous[:,:2]=forward
    reverse_labels,_,_=correspondence_labels(torch.linalg.inv(homogeneous)[:,:2],batch['sar_aug_valid_mask'],batch['optical_valid_mask'])
    training=config['training'];weight=training['no_match_loss_weight']
    coarse=(coarse_ce(output['row_logits'],labels,weight)+coarse_ce(output['reverse_logits'],reverse_labels,weight))/2
    fine=coarse.new_zeros(());fine_pairs=0
    bootstrap=step<training['fine_gt_bootstrap_steps']
    for i in range(len(forward)):
        optical,_=output['representations']
        if bootstrap:
            source_ids=torch.where(positive[i])[0]
            a=RepresentativeAssociations(i,source_ids,labels[i,source_ids],
                coarse.new_ones(len(source_ids)),torch.ones_like(source_ids,dtype=torch.bool),source_ids)
            expected=targets[i,source_ids]
        else:
            a=model.associate(output,i)
            source=optical.representative_anchors[i,a.source_ids]
            centers=output['representations'][1].representative_anchors[i,a.target_ids]
            expected=source@forward[i,:,:2].T+forward[i,:,2]
            inside=((expected-centers).abs()<=6).all(-1)&((expected>=0)&(expected<=255)).all(-1)
            a=_select(a,inside);expected=expected[inside]
        cap=training['fine_training_samples_per_pair']
        if len(a.source_ids)>cap:
            choose=torch.linspace(0,len(a.source_ids)-1,cap,device=forward.device).long()
            a=_select(a,choose);expected=expected[choose]
        if len(a.source_ids):
            localized=model.localize(output,a)
            if localized.valid_mask.any():
                fine+=F.smooth_l1_loss(localized.target_points[localized.valid_mask],expected[localized.valid_mask])
                fine_pairs+=int(localized.valid_mask.sum())
    fine=fine/len(forward)
    total=coarse+training['fine_loss_weight']*fine
    with torch.no_grad():
        prediction=output['row_logits'].argmax(-1)
        accuracy=(prediction[positive]==labels[positive]).float().mean() if positive.any() else coarse.new_zeros(())
    return total,dict(coarse=float(coarse.detach()),fine=float(fine.detach()),positive_coarse_accuracy=float(accuracy),
        fine_training_pairs=fine_pairs,fine_window_mode='GT_bootstrap_training_only' if bootstrap else 'predicted_coarse_training')
