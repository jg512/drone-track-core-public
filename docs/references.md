# References

[← Back to the README](../README.md) · See also: [Datasets](datasets.md)

The papers this work builds on, and what we took from each. We kept the list to the ones that shaped a real decision.

## Tracking

* **R. E. Kalman (1960). A new approach to linear filtering and prediction problems.** *Journal of Basic Engineering*
  82(1), 35–45. The Kalman filter: keep a best estimate plus its uncertainty, predict, correct with each measurement.
  Every track in `tracker.py` is one (extended) Kalman filter.
* **A. D. Straw, K. Branson, T. R. Neumann, M. H. Dickinson (2011). Multi-camera real-time three-dimensional tracking
  of multiple flying animals.** *Journal of the Royal Society Interface* 8(56), 395–409.
  [doi:10.1098/rsif.2010.0230](https://doi.org/10.1098/rsif.2010.0230) · [arXiv:1001.4297](https://arxiv.org/abs/1001.4297).
  "flydra": many inexpensive cameras, one extended Kalman filter per animal updated directly from 2D detections in any
  camera, nearest-neighbour association. Built to track flies and birds; our 3D tracker follows the same structure and
  adds what outdoor scenes need (clutter map, re-identification, single-camera depth hypotheses).
* **H. W. Kuhn (1955). The Hungarian method for the assignment problem.** *Naval Research Logistics Quarterly* 2,
  83–97. Optimal one-to-one matching of detections to tracks.
* **J. Li, J. Murray, D. Ismaili, K. Schindler, C. Albl (2020). Reconstruction of 3D flight trajectories from ad-hoc
  camera networks.** IROS 2020. [arXiv:2003.04784](https://arxiv.org/abs/2003.04784). The ETH multi-camera drone
  dataset with RTK ground truth that all our 3D numbers come from.

## Detecting tiny moving objects

* **Y.-C. Huang, I.-N. Liao, C.-H. Chen, T.-U. İk, W.-C. Peng (2019). TrackNet: a deep learning network for tracking
  high-speed and tiny objects in sports applications.** AVSS 2019. [arXiv:1907.03698](https://arxiv.org/abs/1907.03698).
  Feeding several consecutive frames into the network lets it learn the motion of a tiny, blurry ball, not just its
  look. Our CNN does the same on a much smaller scale: three frames plus two difference images per 24×24 crop.
* **Z.-W. Sun et al. (2024). FBD-SV-2024: flying bird object detection dataset in surveillance video.**
  [arXiv:2409.00317](https://arxiv.org/abs/2409.00317). Real birds in surveillance video; our planned bird false-alarm
  test.

## Telling drones from birds by how they fly

* **F. Svanström, F. Alonso-Fernandez, C. Englund (2021). A dataset for multi-sensor drone detection.** *Data in Brief*
  39, 107521. [arXiv:2111.01888](https://arxiv.org/abs/2111.01888). The Halmstad dataset with drones, birds, planes
  and helicopters in close / medium / distant bins, which our classifier is trained and tested on.
* **F. Svanström, F. Alonso-Fernandez, C. Englund (2022). Drone detection and tracking in real-time by fusion of
  different sensing modalities.** *Drones* 6(11), 317. [arXiv:2207.01927](https://arxiv.org/abs/2207.01927). Per-distance
  results on the same data; shows that combining evidence suppresses false alarms.
* **S. Luesutthiviboon et al. (2026). Improving visual differentiation of drones and birds in aerial surveillance using
  trajectory features.** *Neural Computing and Applications* 38(12).
  [doi:10.1007/s00521-026-12080-5](https://doi.org/10.1007/s00521-026-12080-5). Adding trajectory features to appearance
  improves drone/bird classification, most for small objects. The same reason our classifier looks at flight style.
* **TU Delft MSc thesis: Classification of birds and drones exploiting kinematic properties for surveillance radars
  using machine learning techniques.** [repository.tudelft.nl](https://repository.tudelft.nl/record/uuid:96cc142c-ddf6-4823-baf5-1a6a27b97b51).
  Birds and drones have different "track behaviour"; kinematic features alone separate them well with standard
  machine-learning models such as tree ensembles.
* **J. H. Friedman (2001). Greedy function approximation: a gradient boosting machine.** *Annals of Statistics* 29(5),
  1189–1232. The model family behind our track classifier (scikit-learn's histogram gradient boosting).

## Deciding when to raise an alarm

* **A. Wald (1945). Sequential tests of statistical hypotheses.** *Annals of Mathematical Statistics* 16(2), 117–186.
  The sequential probability ratio test (SPRT): add up evidence over time and stop at a fixed odds threshold. This is
  how the WATCH (9:1) and alarm (99:1) levels work.

## Turret

* **A. Lukežič, T. Vojíř, L. Čehovin, J. Matas, M. Kristan (2017). Discriminative correlation filter with channel and
  spatial reliability.** CVPR 2017. The CSRT tracker in OpenCV that the turret helper uses.
* **N. Jiang et al. (2021). Anti-UAV: a large multi-modal benchmark for UAV tracking.** [github.com/ZhaoJ9014/Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV).
  Infrared turret-style clips we tested the turret on.
