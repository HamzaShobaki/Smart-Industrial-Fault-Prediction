{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "810a4607",
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate\n",
    "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.pipeline import Pipeline\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score, precision_score, accuracy_score"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "4628b702",
   "metadata": {},
   "outputs": [],
   "source": [
    "df = pd.read_csv(\"ai4i2020.csv\")\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "6561c608",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Missing values:\n",
      " UDI                        0\n",
      "Product ID                 0\n",
      "Type                       0\n",
      "Air temperature [K]        0\n",
      "Process temperature [K]    0\n",
      "Rotational speed [rpm]     0\n",
      "Torque [Nm]                0\n",
      "Tool wear [min]            0\n",
      "Machine failure            0\n",
      "TWF                        0\n",
      "HDF                        0\n",
      "PWF                        0\n",
      "OSF                        0\n",
      "RNF                        0\n",
      "dtype: int64\n",
      "Duplicates: 0\n"
     ]
    }
   ],
   "source": [
    "print(\"Missing values:\\n\", df.isnull().sum())\n",
    "print(\"Duplicates:\", df.duplicated().sum())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "16398563",
   "metadata": {},
   "outputs": [],
   "source": [
    "X = df.drop(['UDI', 'Product ID', 'Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'], axis=1)\n",
    "y = df['Machine failure']"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "1ba2c1ca",
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.3, random_state=42, stratify=y\n",
    ")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "9f1921f3",
   "metadata": {},
   "outputs": [],
   "source": [
    "numeric_features = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']\n",
    "categorical_features = ['Type']\n",
    "\n",
    "preprocessor = ColumnTransformer(\n",
    "    transformers=[\n",
    "        ('num', StandardScaler(), numeric_features),\n",
    "        ('cat', OneHotEncoder(drop='first'), categorical_features)\n",
    "    ]\n",
    ")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "1954fffd",
   "metadata": {},
   "outputs": [],
   "source": [
    "models = {\n",
    "    \"Logistic Regression (Ridge - L2)\": LogisticRegression(penalty='l2', C=1.0, solver='liblinear', class_weight='balanced', random_state=42),\n",
    "    \"Logistic Regression (Lasso - L1)\": LogisticRegression(penalty='l1', C=1.0, solver='liblinear', class_weight='balanced', random_state=42)\n",
    "}"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "a9db0a41",
   "metadata": {},
   "outputs": [],
   "source": [
    "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n",
    "scoring = ['accuracy', 'precision', 'recall', 'f1_macro']\n",
    "results = []"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "bb3d777c",
   "metadata": {},
   "outputs": [],
   "source": [
    "for name, clf in models.items():\n",
    "    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', clf)])"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 17,
   "id": "62190a6d",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "============== Logistic Regression (Ridge - L2) (Test Set) ==============\n",
      "              precision    recall  f1-score   support\n",
      "\n",
      "           0       0.99      0.83      0.91      2898\n",
      "           1       0.14      0.79      0.24       102\n",
      "\n",
      "    accuracy                           0.83      3000\n",
      "   macro avg       0.57      0.81      0.57      3000\n",
      "weighted avg       0.96      0.83      0.88      3000\n",
      "\n"
     ]
    },
    {
     "data": {
      "image/png": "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",
      "text/plain": [
       "<Figure size 500x400 with 2 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    },
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "============== Logistic Regression (Lasso - L1) (Test Set) ==============\n",
      "              precision    recall  f1-score   support\n",
      "\n",
      "           0       0.99      0.83      0.90      2898\n",
      "           1       0.14      0.79      0.24       102\n",
      "\n",
      "    accuracy                           0.83      3000\n",
      "   macro avg       0.57      0.81      0.57      3000\n",
      "weighted avg       0.96      0.83      0.88      3000\n",
      "\n"
     ]
    },
    {
     "data": {
      "image/png": "iVBORw0KGgoAAAANSUhEUgAAAdMAAAGICAYAAAAatwqZAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjIsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvgI3uAAAAAAlwSFlzAAAPYQAAD2EBqD+naQAAO4tJREFUeJzt3Qd8FNX68PEntBB6lxoQBKSDVOkKF1QQ9KoUUcArClwrICJeOmIEaQoqiIh0FEWKIM2rCNIRVBSQjjTpHUKb9/Oc+999d5NJMtndbDbJ7+tnJTt7dnb27Mw8c855ZibMsixLAACAz9L5/lYAAEAwBQAgAGiZAgDgJ4IpAAB+IpgCAOAngikAAH4imAIA4CeCKQAAaTGYHj9+XLp37y61atWSu+++W7777ruAf8aXX35p5n3kyJGAzzslS4v18uKLL0qrVq1Cfp4Qefzxx+W5555L1qro2rWrvP766/wcSeThhx+WsWPHSqoIppcvX5YPP/xQHnnkEalevbrUqVNH2rRpI++//76cO3dOklrbtm1l/fr1Mm7cOJk/f77Url074J+h32PXrl1y48YNCbbly5ebgKUP/dtO79693WV8MXPmTPPev//+O8XVy5IlS4L6uYcPH5Z9+/Yl+n26U3/00UcDOk87ffv2da8L+qhcubI8+OCD8sEHHyTL75ScDhw4IH/99Veyff6aNWvkk08+kY4dO3pN/9e//mUO/tOifzn87tu2bTPrcrVq1eLdN+n+f8CAAaZRFVKsRNq8ebNVtGhR66677rI+/PBDa+PGjdamTZusDz74wCpVqpSVN29eKylduHBBL39ojRo1Kkk/59y5c9aOHTus69evW8E2d+5c8x0zZsxoPfbYY7Fev3TpkpUtWzbzug8/oTFu3Djz3r/++ivF1cvs2bOD+rmHDx+29u3bl+j3NW/e3KpSpUpA52mnU6dOpl62bNlifhvdJgcPHmylS5fOatmypZWWHDhwINHrdCA1bdrU/O4xNWnSxMqZM6eVFjVx8N11fa1atar19ttvW23atIl333Tz5k2rYMGC1muvvWaFkgyJCbx6JPDQQw9JsWLF5Pvvv5fs2bO7X6tRo4Z07tzZdHEkpWPHjpl/c+TIkaSfkzNnTvNITtq6WLRokZw5c0by5Mnj1dUaHR0t//jHP4LeSguFegm2IkWKpIh5lilTRrJly2b+rlmzpmn5Tp06VbZs2WJ6kNKC4sWLJ9tn79692ww5zZgxI9mWIaXq3bu3aW2qV199Nd6y6dOnlyeffFKmTJkib731loSHh0uK6+Z999135cSJE6b7yDOQumTJkkU+++wzr2naVNfxg3vvvVeqVq1quoP/+9//epXRStFmvXYh6t8NGzY0G/9rr70mly5dcpfr37+/PPDAA+6/9T0NGjQwz6OioqRKlSqxlumHH34w5X7++Wf3NA1E7733njRv3tx0KejY1ccffyw3b95McGwwkN8nIdqdoSvOrFmzYs2/ZcuWkj9//ji/rz7KlStnPvfpp5+WtWvXusuMGDHCrISqcePG7vLr1q3zWv6zZ8+aListU6lSJdt6uX79ugn6TZs2latXr7o/4/bt29KuXTtTT3owEEwbN26Up556Su655x7TvfTSSy+Z7r+Y9ECkRYsW5nfU8nv27DH1EjPw2I1valdiz549zW+rgatDhw7y448/ul/Xg07t8tu5c6e7fj3Xz7jGTPfv32/mW7duXTNf7Sr+888/faoH/f4q5vsvXLggb7/9tvldtUtY62Du3Lmx3q/LrvWi9aO/8cqVK91d7b///ru73Pjx4820a9eumX2D1olnt95vv/0mzz//vPk+ukxdunSJtUw6dKB5EPXq1TPDNto1qN1+iS0T15ipLvsTTzxhvovWbZ8+fcy+zJPuD1555RU5deqU/Pvf/zbLquv1V1995ai+582bp91EZj6+0O/mWlcqVKhg6lH3czGHzgJVV07rJRgiIiISVb5Zs2Zy+vRps78LGYlpxmo3bqFChRyXP3TokFW4cGGrXLly1vz58601a9ZYXbt2tcLCwkwXscu7775rmvVvvPGG9eabb1rr16+3pk2bZuXIkcNq166du9yxY8esJUuWmLJDhw41XVq7d+82r73yyitWeHh4rGVYtGiRKb969WqvbjHtJpg1a5a1detWa/HixVb37t2tIUOGuMtMmjTJvG///v1J9n0S6s7UZe/QoYNVvXp192t79+41n7dgwQJ3917MLmCtF3388ccf1vfff2917tzZSp8+vbVu3TpT5sSJE1a/fv3Me3/44Qd3+cuXL3stv9Zpnz59rJ9++sndpWJXL9r1r3Wvy+MyYMAAs5wLFy60gtnNq2UyZMhgtW3b1lq1apX5bWvXrm3lzp3b+u2339zl9PfQ5XvuuefM76j1ef/995supqxZs3rNs3Xr1laFChXczy9evGiVKFHCaty4sbV8+XLr559/tubMmWPdd9991oYNG0wZ7cKtX7++dffdd7vrd9euXXHOU+nyave9vk/XLx0+mTx5slWxYsV468W1HuhyedLfTqevWLHCPU1/+7Jly5phGq1H/YwxY8ZYWbJksQYNGuQut337drO+NmjQwFq6dKlZj7RuunXrZuap73MZOHCgmdajRw/zu69du9Z8tvr666+tTJkymfV+5cqVZjts3769lT17dlNv6siRI1aePHmsRx991KyPuj5NnTrVqlGjhrurz0kZpdtKzG5W15CGbuO6LusyaR3ocJV2t3vu3x566CGrRYsW1ueff2622y5dupj36vdPiL63ZMmSPnd16vdwrSvbtm0zv48uZ61atawbN24EvK6c1ou/miSyi1v3OwkNQZ09e9a9jw0VjoPprVu3zBiMblxO6UaTOXNm8+N60nFAna4btufOO2YfuAZM/UzP9+uKpmV1p+4pMcFUd1h9+/aNVdZzHNAuaCTF90komOqOUP92BYL+/ftbBQoUMBuXXTCNS506daxHHnnE0Zipa/lffPFF97Tbt2/HWS/qo48+MtMnTpxoffvtt+Z72tVxUgbTa9euWfnz57fq1q3rNV2DTL58+axGjRqZ51evXjVj+7rz83T06FErIiIiwWCqO1ZdDt0BxbcOxTdmGnOe+nsWL17cqly5shkTimueToOpBirdoWrQ9Hx/x44dzfof83d/7733zAGX63fVutE6cx1gudYBHdeKK5h67ti0rOY35MqVy3bcVgOE6/eYPn26ef/Bgwe9yug8XHXhpIxdMNVtUrfNJ554wut9Gix0f6EHq57BVA/EdB/jud+LjIw0v1dCNBC5vlOgxkw1qOr31gOaQNZVYuolFIOp0oO9xx9/3AoVjrt5b926ZbruMmbM6LjVu3jxYjOuV7hwYa/pzzzzjOkSinlKi3ZretKuIv1MHYsI9HiVdmtp96x+L5eEvltyfJ/7779fIiMjTfe5HvzoGJh2vWXIEPdw9zfffCPt27c33ZXa1evqltNuu8TQebiEhYXFW7Zbt25muV5++WUznqFdVEOHDo33PVoPnlmo+vCn20a7d0+ePCmdOnXymq7jiNr9t3r1atPFuWHDBtNFpMvpqVChQma5E6K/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",
      "text/plain": [
       "<Figure size 500x400 with 2 Axes>"
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n",
    "\n",
    "scoring = ['accuracy', 'precision', 'recall', 'f1_macro']\n",
    "\n",
    "results = []\n",
    "\n",
    "for name, clf in models.items():\n",
    "\n",
    "    pipe = Pipeline(steps=[\n",
    "        ('preprocessor', preprocessor),\n",
    "        ('classifier', clf)\n",
    "    ])\n",
    "\n",
    "    cv_scores = cross_validate(\n",
    "        pipe, X_train, y_train, cv=cv, scoring=scoring\n",
    "    )\n",
    "\n",
    "    pipe.fit(X_train, y_train)\n",
    "\n",
    "    y_pred = pipe.predict(X_test)\n",
    "\n",
    "    results.append({\n",
    "        \"Model\": name,\n",
    "        \"CV Accuracy\": cv_scores['test_accuracy'].mean(),\n",
    "        \"CV Precision (Fault)\": cv_scores['test_precision'].mean(),\n",
    "        \"CV Recall (Fault)\": cv_scores['test_recall'].mean(),\n",
    "        \"CV Macro-F1\": cv_scores['test_f1_macro'].mean(),\n",
    "        \"Test Macro-F1\": f1_score(y_test, y_pred, average='macro'),\n",
    "        \"Test Recall (Fault)\": recall_score(y_test, y_pred)\n",
    "    })\n",
    "\n",
    "    print(f\"\\n============== {name} (Test Set) ==============\")\n",
    "    print(classification_report(y_test, y_pred))\n",
    "\n",
    "    cm = confusion_matrix(y_test, y_pred)\n",
    "\n",
    "    plt.figure(figsize=(5, 4))\n",
    "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')\n",
    "    plt.title(f'Confusion Matrix - {name}')\n",
    "    plt.ylabel('Actual')\n",
    "    plt.xlabel('Predicted')\n",
    "    plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 16,
   "id": "001e0e27",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/html": [
       "<div>\n",
       "<style scoped>\n",
       "    .dataframe tbody tr th:only-of-type {\n",
       "        vertical-align: middle;\n",
       "    }\n",
       "\n",
       "    .dataframe tbody tr th {\n",
       "        vertical-align: top;\n",
       "    }\n",
       "\n",
       "    .dataframe thead th {\n",
       "        text-align: right;\n",
       "    }\n",
       "</style>\n",
       "<table border=\"1\" class=\"dataframe\">\n",
       "  <thead>\n",
       "    <tr style=\"text-align: right;\">\n",
       "      <th></th>\n",
       "      <th>Model</th>\n",
       "      <th>CV Accuracy</th>\n",
       "      <th>CV Precision (Fault)</th>\n",
       "      <th>CV Recall (Fault)</th>\n",
       "      <th>CV Macro-F1</th>\n",
       "      <th>Test Macro-F1</th>\n",
       "      <th>Test Recall (Fault)</th>\n",
       "    </tr>\n",
       "  </thead>\n",
       "  <tbody>\n",
       "    <tr>\n",
       "      <th>0</th>\n",
       "      <td>Logistic Regression (Ridge - L2)</td>\n",
       "      <td>0.824571</td>\n",
       "      <td>0.140635</td>\n",
       "      <td>0.814539</td>\n",
       "      <td>0.570241</td>\n",
       "      <td>0.573808</td>\n",
       "      <td>0.794118</td>\n",
       "    </tr>\n",
       "    <tr>\n",
       "      <th>1</th>\n",
       "      <td>Logistic Regression (Lasso - L1)</td>\n",
       "      <td>0.824714</td>\n",
       "      <td>0.140715</td>\n",
       "      <td>0.814539</td>\n",
       "      <td>0.570350</td>\n",
       "      <td>0.573524</td>\n",
       "      <td>0.794118</td>\n",
       "    </tr>\n",
       "  </tbody>\n",
       "</table>\n",
       "</div>"
      ],
      "text/plain": [
       "                              Model  CV Accuracy  CV Precision (Fault)  \\\n",
       "0  Logistic Regression (Ridge - L2)     0.824571              0.140635   \n",
       "1  Logistic Regression (Lasso - L1)     0.824714              0.140715   \n",
       "\n",
       "   CV Recall (Fault)  CV Macro-F1  Test Macro-F1  Test Recall (Fault)  \n",
       "0           0.814539     0.570241       0.573808             0.794118  \n",
       "1           0.814539     0.570350       0.573524             0.794118  "
      ]
     },
     "metadata": {},
     "output_type": "display_data"
    }
   ],
   "source": [
    "results_df = pd.DataFrame(results)\n",
    "display(results_df)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.15"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
