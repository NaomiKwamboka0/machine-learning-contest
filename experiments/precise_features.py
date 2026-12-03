import sys,time; R=sys.argv[1]; sys.path.insert(0,R+"/src")
import numpy as np, lightgbm as lgb, pandas as pd
from data_io import load_all,LABELS
import train as T
from features import add_group_zscores
from precise import precise_features
if __name__=="__main__":
    Xa,Xb,tr,te,b=load_all(); t=time.time()
    if "--time" in sys.argv:
        precise_features(Xa[:1000],tr.iloc[:1000].reset_index(drop=True),b); print("1000 rows",time.time()-t); sys.exit()
    P=T.cached_features("precise_train_v1",lambda:precise_features(Xa,tr,b)); Q=T.cached_features("precise_test_v1",lambda:precise_features(Xb,te,b))
    print("built",time.time()-t,flush=True)
    y=np.array([LABELS.index(v) for v in tr.label])
    F,Ft=add_group_zscores(T.cached_features("train_v1",None),T.cached_features("test_v1",None))
    F=pd.concat([F,P],axis=1); Ft=pd.concat([Ft,Q],axis=1)
    o=np.load(R+"/outputs/oof_proba_before_cleaning.npy"); sus=(o[np.arange(len(y)),y]<.05)&(o.max(1)>.9)
    oof,tp,folds,m=T.oof_predict(lambda:lgb.LGBMClassifier(**T.LGB_PARAMS),F,y,Ft,drop_mask=sus)
    from sklearn.metrics import f1_score,confusion_matrix
    w,s=T.tune_class_weights(oof,y); print("raw",f1_score(y,oof.argmax(1),average="macro"),"tuned",s,np.round(folds,4))
    print(LABELS); print(confusion_matrix(y,(oof*w).argmax(1)))
    print(pd.Series(m.booster_.feature_importance("gain"),index=F.columns).sort_values(ascending=False).head(15).round(0))
    np.save(R+"/cache/exp_precise_oof.npy",oof); np.save(R+"/cache/exp_precise_test.npy",tp)
