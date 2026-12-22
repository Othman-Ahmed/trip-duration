# Makes charts from the model comparison table that the notebook saved.
# Run from the project folder:  python reports/plot_results.py
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('reports/model_comparison.csv', index_col='model')
df = df.sort_values('RMSE tuned')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df[['RMSE default', 'RMSE tuned']].plot(kind='barh', ax=axes[0])
axes[0].invert_yaxis()
axes[0].set_title('RMSE before vs after GridSearch (lower is better)')
axes[0].set_xlabel('minutes')

df['R2 tuned'].plot(kind='barh', ax=axes[1], color='green')
axes[1].invert_yaxis()
axes[1].set_title('R2 after GridSearch (higher is better)')
axes[1].set_xlim(0, 1)

plt.tight_layout()
plt.savefig('reports/model_results.png', dpi=120)
print('saved reports/model_results.png')


