import sys
import numpy as np, lightgbm as lgb
from sklearn.metrics import f1_score
ROOT=sys.argv[1]; sys.path.insert(0, ROOT+"/src")
from data_io import LABELS, load_all
from features import add_group_zscores
import train as T
_,_,train,test,_ = load_all()
y=np.array([LABELS.index(v) for v in train.label])
F=T.cached_features("train_v1",None); Ft=T.cached_features("test_v1",None); F,Ft=add_group_zscores(F,Ft)
o=np.load(ROOT+"/outputs/oof_proba_before_cleaning.npy"); sus=(o[np.arange(len(y)),y]<0.05)&(o.max(1)>0.9)
class Bag:
    def __init__(s, params, seeds): s.ms=[lgb.LGBMClassifier(**{**params,"random_state":r}) for r in seeds]
    def fit(s,X,y): [m.fit(X,y) for m in s.ms]; return s
    def predict_proba(s,X): return np.mean([m.predict_proba(X) for m in s.ms],0)
variants={
 "seeds3": (T.LGB_PARAMS,[42,7,99]),
 "leaves63_lr03": ({**T.LGB_PARAMS,"num_leaves":63,"learning_rate":0.03,"n_estimators":900,"min_child_samples":30,"colsample_bytree":0.5},[42]),
}
for name,(p,seeds) in variants.items():
    oof,tp,folds,_=T.oof_predict(lambda: Bag(p,seeds),F,y,Ft,drop_mask=sus)
    w,sw=T.tune_class_weights(oof,y)
    print(f"{name:16s} raw {f1_score(y,oof.argmax(1),average='macro'):.4f} tuned {sw:.4f} folds {np.round(folds,4)}",flush=True)
    np.save(ROOT+f"/cache/exp_{name}_oof.npy",oof); np.save(ROOT+f"/cache/exp_{name}_test.npy",tp)
