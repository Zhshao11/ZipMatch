"""GT-free observation and exact local-selection replay. No production edits.

The temporary wrappers retain original return objects without touching tensors.
Use sequentially in a diagnostic process; not a concurrent serving interface.
"""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import numpy as np
import torch
from .m1 import minimal_pipeline as pipeline
from .m1.recovery import RecoveredMemberPairs, stable_priority


@contextmanager
def capture_stages():
    captured = {}
    with ExitStack() as stack:
        for name in ['correlate_representations', 'select_support_pairs', 'recover_members', 'localize_member_pairs']:
            original = getattr(pipeline, name)
            def observe(*args, _name=name, _original=original, **kwargs):
                result = _original(*args, **kwargs)
                captured[_name] = result
                if _name == 'select_support_pairs':
                    captured['packs'] = args[:2]
                    captured['associations'] = args[2]
                    # recover_members mutates the diagnostic dictionary later.
                    captured['selection_counts'] = dict(result[1])
                return result
            stack.enter_context(patch.object(pipeline, name, observe))
        yield captured


def pair_set(records):
    return {(int(r['source']), int(r['target'])) for r in records}


def serial_record(source, target, domain, score, rep_source, rep_target, association, allowed=True):
    return dict(source=int(source), target=int(target), domain=int(domain), score=float(score),
                representative_source=int(rep_source), representative_target=int(rep_target),
                association=int(association), allowed=bool(allowed))


def filter_records(records, p_max, f_max):
    """Pure deterministic reconstruction of score/conflict/P/F, with reasons."""
    score_kept = [r for r in records if r['allowed'] and np.isfinite(r['score'])]
    priority = sorted(score_kept, key=lambda r: (-r['score'], r['source'], r['target'],
                                               r['representative_source'], r['representative_target']))
    seen_pair, used_o, used_s, kept, removed = set(), set(), set(), [], []
    for r in priority:
        pair = (r['source'], r['target'])
        if pair in seen_pair:
            removed.append(dict(record=r, reason='duplicate_record')); continue
        seen_pair.add(pair)
        if pair[0] in used_o or pair[1] in used_s:
            removed.append(dict(record=r, reason='member_conflict')); continue
        used_o.add(pair[0]); used_s.add(pair[1]); kept.append(r)
    unique = list(kept)
    p_kept = kept[:p_max]
    removed.extend(dict(record=r, reason='p_budget') for r in kept[p_max:])
    f_kept = p_kept[:f_max]
    removed.extend(dict(record=r, reason='f_budget') for r in p_kept[f_max:])
    removed.extend(dict(record=r, reason='score_or_norm_filter') for r in records if not r['allowed'] or not np.isfinite(r['score']))
    final = sorted(f_kept, key=lambda r: (r['source'], r['target']))
    return dict(score_kept=score_kept, conflict_kept=unique, p_kept=p_kept, final=final, removed=removed)


@torch.inference_mode()
def replay_local_selection(packs, associations, chosen, cfg):
    """No GT. Mirror exact bmm shapes/dtypes/order, expose prefilter S3 and edges."""
    optical, sar = packs; a = associations; b = a.batch_index
    om = optical.members[b, a.source_ids[chosen]]
    sm = sar.members[b, a.target_ids[chosen]]
    ov = optical.member_valid[b, a.source_ids[chosen]]
    sv = sar.member_valid[b, a.target_ids[chosen]]
    fo = optical.representation.original_feature_reference.descriptors[b]
    fs = sar.representation.original_feature_reference.descriptors[b]
    mutual_records, edges, domains = [], [], []
    for i, aid in enumerate(chosen.tolist()):
        domains.append(dict(source=int(a.source_ids[aid]), target=int(a.target_ids[aid]),
                            association=int(a.association_ids[aid]), probability=float(a.scores[aid]),
                            source_members=om[i][ov[i]].tolist(), target_members=sm[i][sv[i]].tolist()))
    for no in range(1, om.shape[1]+1):
        for ns in range(1, sm.shape[1]+1):
            ids = torch.where((ov.sum(-1)==no)&(sv.sum(-1)==ns))[0]
            if not len(ids): continue
            source = om[ids][ov[ids]].reshape(-1, no)
            target = sm[ids][sv[ids]].reshape(-1, ns)
            q, k = fo[source].float(), fs[target].float()
            local = torch.bmm(q, k.transpose(1, 2))
            rows, cols = local.argmax(-1), local.argmax(-2)
            norm_o, norm_s = q.norm(dim=-1), k.norm(dim=-1)
            # CPU copies only after all exact production-like operations.
            lc, qc, kc = local.float().cpu().numpy(), norm_o.cpu().numpy(), norm_s.cpu().numpy()
            rc, cc = rows.cpu().numpy(), cols.cpu().numpy()
            source_cpu, target_cpu = source.cpu().tolist(), target.cpu().tolist()
            for g, di in enumerate(ids.tolist()):
                domain = domains[di]
                for u, sid in enumerate(source_cpu[g]):
                    for v, tid in enumerate(target_cpu[g]):
                        allowed = np.isfinite(lc[g,u,v]) and lc[g,u,v]>=cfg.minimum_member_similarity and qc[g,u]>1e-8 and kc[g,v]>1e-8
                        record = serial_record(sid, tid, di, lc[g,u,v], domain['source'], domain['target'], domain['association'], allowed)
                        record['row_rank'] = 1 + sum((lc[g,u,j]>lc[g,u,v]) or (lc[g,u,j]==lc[g,u,v] and target_cpu[g][j]<tid) for j in range(ns))
                        record['column_rank'] = 1 + sum((lc[g,j,v]>lc[g,u,v]) or (lc[g,j,v]==lc[g,u,v] and source_cpu[g][j]<sid) for j in range(no))
                        edges.append(record)
                        if int(rc[g,u])==v and int(cc[g,v])==u and np.isfinite(lc[g,u,v]):
                            mutual_records.append(record)
    # Python stable tie order can matter for duplicate rows; production concatenates
    # by support size then source row, exactly the iteration order above.
    filtered = filter_records(mutual_records, cfg.p_max, cfg.f_max)
    return dict(domains=domains, all_edges=edges, S3=mutual_records, **filtered)


def assert_replay_equal(replay, recovered):
    rows = replay['final']
    assert [r['source'] for r in rows] == recovered.source_ids.tolist()
    assert [r['target'] for r in rows] == recovered.target_ids.tolist()
    assert [r['association'] for r in rows] == recovered.association_ids.tolist()
    assert [r['score'] for r in rows] == recovered.member_scores.float().tolist()
    assert len(replay['all_edges']) == recovered.diagnostics['actual_local_correlation_elements']


def owner_map(pack):
    n = pack.representation.support.original_count
    result = np.full(n, -1, dtype=np.int64)
    for i, (members, valid) in enumerate(zip(pack.members[0].cpu().numpy(), pack.member_valid[0].cpu().numpy())):
        result[members[valid]] = i
    return result


def domain_set(associations, chosen=None):
    if chosen is None: chosen = torch.arange(len(associations.source_ids), device=associations.source_ids.device)
    return set(zip(associations.source_ids[chosen].tolist(), associations.target_ids[chosen].tolist()))


def stage_sets(G, owners, S1, S2, S3, S4):
    G = set(G)
    h1 = {(u,v) for u,v in G if (int(owners[0][u]),int(owners[1][v])) in S1}
    h2 = {(u,v) for u,v in G if (int(owners[0][u]),int(owners[1][v])) in S2}
    s3, s4 = set(S3), set(S4)
    unexpected = dict(S2_domains_outside_S1=sorted(S2-S1), S3_pairs_outside_S2=sorted((u,v) for u,v in s3 if (int(owners[0][u]),int(owners[1][v])) not in S2), S4_pairs_outside_S3=sorted(s4-s3))
    h3, h4 = h2&s3, h2&s3&s4
    assert h4 <= h3 <= h2 <= h1 <= G
    return [G,h1,h2,h3,h4], unexpected


def ratio(n, d): return n/d if d else None


def stage_counts(sets):
    G,h1,h2,h3,h4=sets
    return dict(G=len(G), H1=len(h1), H2=len(h2), H3=len(h3), H4=len(h4),
                end_to_end=[ratio(len(h),len(G)) for h in sets[1:]],
                conditional=[ratio(len(b),len(a)) for a,b in zip(sets[1:-1],sets[2:])],
                unique_losses=[len(a-b) for a,b in zip(sets[:-1],sets[1:])])


def to_recovered(records, domains, device):
    def ids(key): return torch.tensor([r[key] for r in records],dtype=torch.long,device=device)
    scores = torch.tensor([r['score'] for r in records],dtype=torch.float32,device=device)
    probabilities = torch.tensor([domains[r['domain']]['probability'] for r in records],dtype=torch.float32,device=device)
    return RecoveredMemberPairs(ids('source'),ids('target'),ids('representative_source'),ids('representative_target'),
                                probabilities,scores,ids('association'),dict(enter_refinement=len(records)))
