import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import dagshub

dagshub.init(repo_name='Mlflow',repo_owner='bhushanverma031',mlflow =True)
mlflow.set_tracking_uri("https://dagshub.com/bhushanverma031/Mlflow.mlflow")

# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Define the params for RF model
max_depth = 8
n_estimators = 10
max_leaf_nodes=4

mlflow.set_experiment('My Experiment 2')
with mlflow.start_run(run_name="Random_forest_classifier"):
    rf=RandomForestClassifier(max_depth=max_depth,n_estimators=n_estimators,max_leaf_nodes=max_leaf_nodes)
    rf.fit(X_train,y_train)
    y_pred=rf.predict(X_test)
    accuracy= accuracy_score(y_test,y_pred)
    
    
    mlflow.log_metric('accuracy_score',accuracy)
    mlflow.log_param('max_depth',max_depth)
    mlflow.log_param('n_estimators',n_estimators)
    mlflow.log_param('max_leaf_node',max_leaf_nodes)
    
    cf=confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(12,8))
    sns.heatmap(cf,annot=True,cmap='coolwarm')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    mlflow.log_artifact('confusion_matrix.png')
    mlflow.log_artifact(__file__)
    mlflow.set_tags({'author':'bhushan verma','project':'wine classification'})
    mlflow.sklearn.log_model(rf,'random_forest_classifier')
    print(accuracy)
  