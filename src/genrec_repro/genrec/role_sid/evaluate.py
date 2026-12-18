"""Prefix preservation metrics, explicitly reporting ties and forced Single-SID JSR=0."""
import numpy as np


def common_prefix(a,b):
    # Vectorized matching prefix length; stops counting after the first mismatch.
    return np.cumprod(np.asarray(a)==np.asarray(b),axis=-1).sum(axis=-1)


def usage(codes):
    codes=np.asarray(codes);n=len(codes)
    unique=len(np.unique(codes,axis=0))
    return dict(items=n,unique_semantic_codes=unique,semantic_collision_rate=1-unique/n,
                active_codes_per_level=[len(np.unique(codes[:,j])) for j in range(codes.shape[1])])


def evaluate(hcodes,tcodes,relations):
    hcodes,tcodes=np.asarray(hcodes),np.asarray(tcodes)
    triplets=relations['triplets'];a,b,c=triplets.T if len(triplets) else ([],[],[])
    if len(triplets):
        hab=common_prefix(hcodes[a],hcodes[b]);hac=common_prefix(hcodes[a],hcodes[c])
        tab=common_prefix(tcodes[a],tcodes[b]);tac=common_prefix(tcodes[a],tcodes[c])
        hgood=hab>hac;tgood=tac>tab
        accuracy=dict(history=float(hgood.mean()),target=float(tgood.mean()),joint_satisfaction=float((hgood&tgood).mean()),
                      history_ties=float((hab==hac).mean()),target_ties=float((tab==tac).mean()),
                      either_strict=float((hgood|tgood).mean()))
    else:accuracy={k:None for k in ('history','target','joint_satisfaction','history_ties','target_ties','either_strict')}
    if np.array_equal(hcodes,tcodes) and len(triplets):assert accuracy['joint_satisfaction']==0
    preserve={}
    for role,codes in [('h',hcodes),('t',tcodes)]:
        candidates=relations[role+'_neighbors'];anchors=np.repeat(relations['eligible'],candidates.shape[1]);neighbors=candidates.ravel()
        good=neighbors>=0;anchors=anchors[good];neighbors=neighbors[good]
        lengths=common_prefix(codes[anchors],codes[neighbors])
        preserve[role]={f'prefix_{d}_share':float((lengths>=d).mean()) if len(lengths) else None for d in range(1,codes.shape[1]+1)}
        # Prefix-nearest retrieval has many ties: report expected overlap with true role KNN.
        eligible=relations['eligible'];k=candidates.shape[1];values=[]
        for j,anchor in enumerate(eligible):
            true=candidates[j];true=true[true>=0]
            if len(true)<k or len(eligible)<=k:continue
            distances=common_prefix(codes[anchor][None,:],codes[eligible]);distances[j]=-1
            cut=np.partition(distances,-k)[-k];above=distances>cut;equal=distances==cut
            weight=above.astype(float)+equal*(k-above.sum())/equal.sum()
            truth=np.isin(eligible,true)
            values.append(float(weight[truth].sum()/k))
        preserve[role]['prefix_knn_expected_overlap']=float(np.mean(values)) if values else None
        preserve[role]['prefix_knn_valid_anchors']=len(values)
    return dict(triplet_count=len(triplets),strict_prefix_relation_accuracy=accuracy,neighbor_prefix_preservation=preserve,
                history_usage=usage(hcodes),target_usage=usage(tcodes),same_sid=np.array_equal(hcodes,tcodes),
                scope='In-sample train relation preservation, not recommendation accuracy or independent generalization',
                warning='On opposite strict-order triplets a Single SID necessarily has Joint Satisfaction Rate=0. This is a structural diagnostic, not an unbiased Dual-SID benefit test. Collision metrics exclude disambiguation tokens.')
