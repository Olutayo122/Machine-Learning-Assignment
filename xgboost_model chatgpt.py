"""XGBoost experiments: stratified 80:20 and 70:30."""
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import (confusion_matrix, classification_report, roc_curve,
    precision_recall_curve, roc_auc_score, average_precision_score)
from sklearn.pipeline import Pipeline
from ml_common import (PLOTS, METRICS, MODELS, RANDOM_STATE, SPLITS,
    CV_FOLDS, ensure_dirs, load_xy, make_preprocessor, metrics_dict, json_dump)

def make_model(X, estimator):
    return Pipeline([("preprocessor", make_preprocessor(X)), ("model", estimator)])

def base_xgb():
    return XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
        subsample=1.0, colsample_bytree=1.0, random_state=RANDOM_STATE,
        eval_metric="logloss", objective="binary:logistic", n_jobs=1)

def save_curves(y, probs, prefix, title):
    plt.figure(figsize=(7,5))
    for name,p in probs.items():
        fpr,tpr,_=roc_curve(y,p)
        plt.plot(fpr,tpr,label=f"{name} (AUC={roc_auc_score(y,p):.3f})")
    plt.plot([0,1],[0,1],"--",label="Chance")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(title+" - ROC"); plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS/f"{prefix}_roc.png",dpi=250); plt.close()
    plt.figure(figsize=(7,5))
    for name,p in probs.items():
        pr,rc,_=precision_recall_curve(y,p)
        plt.plot(rc,pr,label=name)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(title+" - Precision-Recall"); plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS/f"{prefix}_pr.png",dpi=250); plt.close()

def save_importance(pipe,prefix,title):
    names=pipe.named_steps["preprocessor"].get_feature_names_out()
    values=pipe.named_steps["model"].feature_importances_
    frame=pd.DataFrame({"feature":names,"importance":values}).sort_values("importance",ascending=False)
    frame.to_csv(METRICS/f"{prefix}_feature_importance.csv",index=False)
    plt.figure(figsize=(9,6))
    sns.barplot(data=frame.head(20),x="importance",y="feature",color="darkorange")
    plt.title(title); plt.xlabel("Feature importance"); plt.ylabel("Feature")
    plt.tight_layout(); plt.savefig(PLOTS/f"{prefix}_feature_importance.png",dpi=250); plt.close()

def round_validation(Xcore,ycore,Xval,yval,split):
    prep=make_preprocessor(Xcore)
    a=prep.fit_transform(Xcore)
    b=prep.transform(Xval)
    estimator=XGBClassifier(n_estimators=500,learning_rate=0.05,max_depth=3,
        subsample=0.9,colsample_bytree=0.9,random_state=RANDOM_STATE,
        eval_metric="logloss",objective="binary:logistic",n_jobs=1)
    estimator.fit(a,ycore,verbose=False)
    rows=[]
    for n in [25,50,100,150,200,300,400,500]:
        p=estimator.predict_proba(b,iteration_range=(0,n))[:,1]
        rows.append({"boosting_rounds":n,"roc_auc":roc_auc_score(yval,p),
                     "pr_auc":average_precision_score(yval,p)})
    frame=pd.DataFrame(rows)
    frame.to_csv(METRICS/f"xgb_round_validation_{split}.csv",index=False)
    plt.figure(figsize=(8,5))
    plt.plot(frame.boosting_rounds,frame.roc_auc,marker="o",label="ROC-AUC")
    plt.plot(frame.boosting_rounds,frame.pr_auc,marker="s",label="PR-AUC")
    plt.xlabel("Boosting rounds"); plt.ylabel("Validation score")
    plt.title(f"XGBoost Validation Performance vs Boosting Rounds ({split})")
    plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS/f"xgb_round_validation_{split}.png",dpi=250); plt.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--target",default=None)
    args=parser.parse_args()
    ensure_dirs()
    X,y,target=load_xy(args.target)
    all_rows=[]

    for split,test_size in SPLITS.items():
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,
            stratify=y,random_state=RANDOM_STATE)
        if ytr.value_counts().min()<CV_FOLDS:
            raise ValueError("Minority class has too few training samples for 5-fold CV.")
        Xcore,Xval,ycore,yval=train_test_split(Xtr,ytr,test_size=0.20,
            stratify=ytr,random_state=RANDOM_STATE)
        round_validation(Xcore,ycore,Xval,yval,split)

        cv=StratifiedKFold(n_splits=CV_FOLDS,shuffle=True,random_state=RANDOM_STATE)
        scoring={"accuracy":"accuracy","precision":"precision","recall":"recall",
                 "f1":"f1","roc_auc":"roc_auc","pr_auc":"average_precision"}
        default=make_model(Xtr,base_xgb())
        cv_result=cross_validate(default,Xtr,ytr,cv=cv,scoring=scoring,
                                 n_jobs=1,return_train_score=False)
        cv_summary={k.replace("test_",""):{"mean":float(np.mean(v)),"std":float(np.std(v))}
                    for k,v in cv_result.items() if k.startswith("test_")}
        json_dump(cv_summary,METRICS/f"xgb_cv_{split}.json")
        default.fit(Xtr,ytr)

        ratio=float((ytr==0).sum()/max((ytr==1).sum(),1))
        params={
            "model__n_estimators":[100,200,300,400,500],
            "model__max_depth":[2,3,4,5,6],
            "model__learning_rate":[0.01,0.03,0.05,0.1,0.2],
            "model__subsample":[0.6,0.7,0.8,0.9,1.0],
            "model__colsample_bytree":[0.6,0.7,0.8,0.9,1.0],
            "model__min_child_weight":[1,2,3,5,7],
            "model__gamma":[0,0.1,0.2,0.5],
            "model__reg_lambda":[0.5,1,2,5,10],
            "model__scale_pos_weight":[1.0,ratio]
        }
        search=RandomizedSearchCV(make_model(Xtr,base_xgb()),params,n_iter=2,
            scoring="average_precision",cv=cv,random_state=RANDOM_STATE,
            n_jobs=1,refit=True,verbose=0)
        search.fit(Xtr,ytr)
        tuned=search.best_estimator_

        model_results,probability_dict={},{}
        for name,model in [("default",default),("tuned",tuned)]:
            pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
            scores=metrics_dict(yte,pred,prob)
            model_results[name]=scores; probability_dict[name]=prob
            print(f"\nXGBoost {split} {name}:\n",json.dumps(scores,indent=2))
            print("\nConfusion matrix:\n",confusion_matrix(yte,pred))
            report=classification_report(yte,pred,zero_division=0,output_dict=True)
            json_dump(report,METRICS/f"xgb_classification_report_{name}_{split}.json")
            json_dump({"confusion_matrix":confusion_matrix(yte,pred).tolist()},
                      METRICS/f"xgb_confusion_{name}_{split}.json")
            cm=confusion_matrix(yte,pred)
            plt.figure(figsize=(5,4))
            sns.heatmap(cm,annot=True,fmt="d",cmap="Oranges",
                xticklabels=["Predicted 0","Predicted 1"],
                yticklabels=["Actual 0","Actual 1"])
            plt.title(f"XGBoost {name.title()} Confusion Matrix ({split})")
            plt.tight_layout(); plt.savefig(PLOTS/f"xgb_confusion_{name}_{split}.png",dpi=250); plt.close()
            dump(model,MODELS/f"xgboost_{name}_{split}.joblib")
            save_importance(model,f"xgb_{name}_{split}",
                f"XGBoost {name.title()} Feature Importance ({split})")
            for metric,value in scores.items():
                all_rows.append({"model":"XGBoost","split":split,
                    "configuration":name,"metric":metric,"value":value})

        save_curves(yte,probability_dict,f"xgb_{split}",f"XGBoost {split}")
        payload={"model":"XGBoost","target":target,"split":split,
            "test_size":test_size,"random_state":RANDOM_STATE,"cv_folds":CV_FOLDS,
            "cv_results":cv_summary,"best_parameters":search.best_params_,
            "best_cv_average_precision":float(search.best_score_),
            "test_results":model_results}
        json_dump(payload,METRICS/f"xgb_metrics_{split}.json")

    pd.DataFrame(all_rows).to_csv(METRICS/"xgboost_metrics_long.csv",index=False)
    print("\nXGBoost runs complete.")

if __name__=="__main__":
    main()
