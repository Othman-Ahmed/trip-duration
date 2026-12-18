# Shows how many trips were left after each cleaning step in the notebook.
# The numbers are copied from the notebook outputs, so no data is needed.
# Run from the project folder:  python reports/cleaning_steps.py
import matplotlib.pyplot as plt

steps = [
    ('2.5% sample', 305_274),
    ('drop missing coordinates', 300_098),
    ('drop duplicates (none)', 300_098),
    ('remove outliers', 296_649),
]
names = [s[0] for s in steps]
rows = [s[1] for s in steps]

for i in range(len(steps)):
    removed = rows[i - 1] - rows[i] if i > 0 else 0
    print(f'{names[i]:<26} rows = {rows[i]:,}   removed = {removed:,}')
print(f'total removed: {rows[0] - rows[-1]:,} ({(rows[0] - rows[-1]) / rows[0]:.1%})')

plt.figure(figsize=(9, 4))
bars = plt.barh(names, rows, color='steelblue')
plt.gca().invert_yaxis()
plt.xlim(290_000, 307_000)
plt.bar_label(bars, labels=[f'{r:,}' for r in rows], padding=3)
plt.title('Number of trips after each cleaning step')
plt.xlabel('trips')
plt.tight_layout()
plt.savefig('reports/cleaning_steps.png', dpi=120)
print('saved reports/cleaning_steps.png')