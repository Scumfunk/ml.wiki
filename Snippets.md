# Snippets

## Common Jupyter

### Upload data to pandas (local)

```
current_dir = os.path.dirname(__file__)
rel_path = os.path.join("data", "data.csv")
abs_path = os.path.join(current_dir, rel_path)

X = pd.read_csv(abs_path)
```

### Installing and using matplotlib
Bash:
```bash
python -mpip install matplotlib
```

Notebook:
```
%matplotlib inline
import matplotlib.pyplot as plt
```

### Installing XGBoost
Note: tested only on arch linux dist

Bash:
```bash
git clone --recursive https://github.com/dmlc/xgboost.git
cd xgboost; make; cd python-package
python setup.py install --user
```
Notebook:
```
import xgboost as xgb
```


## Visualisation and analysis

### Feature importances

```
# Any tree-based classifier from sklearn
model = RandomForestClassifier(n_estimators=1600,
                               n_jobs=8,
                               max_features = None,
                               max_depth=15,
                               random_state=123)
model.fit(X, y)
importances = model.feature_importances_
std = np.std([tree.feature_importances_ for tree in model.estimators_],
             axis=0)
indices = np.argsort(importances)[::-1]

# Print the feature ranking
print("Feature ranking:")

for f in range(X.shape[1]):
    print("%d. feature %d (%f) - %f" % (f + 1, indices[f], importances[indices[f]], std[indices[f]]))

# Plot the feature importances of the forest
plt.figure(figsize=(130,30))
plt.title("Feature importances")
plt.bar(range(X.shape[1]), importances[indices],
       color="r", yerr=std[indices], align="center")
plt.xticks(range(X.shape[1]), indices)
plt.xlim([-1, X.shape[1]])
plt.show()
```

