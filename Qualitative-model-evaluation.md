- IPython notebook 실행
- https://github.com/lovit/synthetic_dataset 에서 soydata 설치하기

```python
import ekmeans
import numpy as np
from soydata.data.clustering.clustering import make_circular_clusters
from soydata.visualize import scatterplot
from soydata.visualize import use_notebook

use_notebook()

X, labels = make_circular_clusters(n_clusters=10, r_min=0.05, r_max=0.15,
    equal_density=True, noise=0.05, seed=0, size_min=150, size_max=250)

data_indices = np.where(labels >= 0)[0]
noise_indices = np.where(labels == -1)[0]

p = scatterplot(X[data_indices], labels=labels, size=3, title='Circular clusters',
    show_inline=False, toolbar_location=None)
p = scatterplot(X[noise_indices], p=p, color='lightgrey')
```

```python
from ekmeans import EKMeans
from ekmeans.debug import draw_scatterplot, draw_scatterplots_batch

model = EKMeans(n_clusters=10, epsilon=0.15, min_size=5, max_depth=5, max_iter=30, coarse_iter=5, merge_similar=True, coverage=0.98, postprocessing=False)
labels_ = model.fit_predict(X, log_dir='./dev/', time_prefix=False, min_size=10)

figures = draw_scatterplots_batch(X, './dev/', height=800, width=800, figure_dir='./dev_figures/', n_labels=20)
```

```
from bokeh.plotting import output_notebook, show
from ekmeans.debug import prepare_ipython_image_slider

widget = prepare_ipython_image_slider('./dev_figures/')
widget
```