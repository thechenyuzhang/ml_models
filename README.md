# Nearest neighbors · Two views of the same decision

One notebook draws the regions where a prediction changes. The other constructs a vote from pixel distances. Both let you inspect how the choice of neighbors affects classification.

| Notebook | Input and decision | What to look for |
| --- | --- | --- |
| [Iris with scikit-learn](kNN_sl.ipynb) | Two sepal measurements, with `k` from 1 through 9 | Compare the nine saved plots near a class boundary. A point close to a sample from a different class may change color as the neighborhood grows. |
| [MNIST with TensorFlow](kNN_tf.ipynb) | A batch of 5,000 reference images and 200 test images, with `K=10` | Pixel differences are summed in absolute value. Negating that distance lets `top_k` return the nearest images, then the graph counts votes by label. |

## Change one decision by hand

Imagine three images in order of increasing distance. Their labels are **4**, **9**, **9**.

| Neighbors included | Votes for 4 | Votes for 9 | Prediction |
| --- | ---: | ---: | --- |
| First | 1 | 0 | 4 |
| All three | 1 | 2 | 9 |

Now inspect the Iris panels for `k = 1` and `k = 3`. Find a patch of color that disappears. Which point used to control that region? The figure explains a decision boundary. Estimating accuracy still requires a separate test set.

<details>
<summary>Open the archived plots and check notebook compatibility</summary>

## Inspect the archive

Run `python3 check_notebooks.py` with the standard library to parse the code cells and check the saved plot count and voting operations. This reads the notebooks without importing TensorFlow or downloading data.

The Iris example uses NumPy, Matplotlib and scikit-learn. The MNIST notebook uses legacy TensorFlow graph sessions and `tensorflow.contrib`. A current TensorFlow install will need a data-loader and graph migration. The sampled batches are not a fixed evaluation split.

</details>

## Sources

The original cells credit the [scikit-learn Iris example](http://ogrisel.github.io/scikit-learn.org/sklearn-tutorial/auto_examples/tutorial/plot_knn_iris.html) and [Mujadded's TensorFlow implementation](https://github.com/Mujadded/knn-with-tensorflow/blob/master/k-nearest.py). See also [Chenyu Zhang's blog](https://chenyuzhang.com/blog/).
