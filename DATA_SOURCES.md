# Velocity data and attribution

These notices cover the flow cases used for the fixed-budget coding experiments. The original creators retain their rights. Data licenses are separate from any terms governing source code. The records linked here describe the original data. Sampling, conversion, prediction and compression for this study are the work of the reproduction package authors.

For attribution when sharing these data or adaptations, retain the creator credits, dataset links, applicable license links, any supplied copyright and disclaimer notices, and the descriptions of changes. Identify any further modifications. The Creative Commons licenses include disclaimers of warranties and limitations of liability. No endorsement by the data providers is implied.

## Original flow cases in the v1.0.2 archive within v1.1.0

The included arrays are derived crops under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Thomas Haas and Johan Meyers, [AWESCO Wind Field Datasets](https://doi.org/10.5281/zenodo.1418676) (2019). Spatial and temporal subsets use the source scaling for SI units.
- Xiaocong Wang and Yanjie Liu, [PALM shallow convection LES output](https://doi.org/10.5281/zenodo.18539571) (2026). Adjacent staggered velocity values were averaged before cropping the 1D-LSM output.
- Jessica Shang and Jonathan Tu, [Cylinder wake PIV data](https://doi.org/10.5281/zenodo.20765567) (2026). The arrays contain two measured velocity components on a planar crop.

## Independent cylinder wake

Peter Renn, Emily Palmer and Morteza Gharib (2025). *Particle-image-velocimetry data of cylinder wakes*, v2. CaltechDATA. [Dataset](https://doi.org/10.22002/g2z1f-nex65) · [Registered rights metadata](https://api.datacite.org/dois/10.22002/g2z1f-nex65) · [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode.en).

The study extracts two-component velocity windows from `Re_240.h5` and `Re_650.h5`. It takes three ten-frame windows from each of 24 selected sequences per condition and crops the arrays to 24 × 32 grid points. The source file name `Re_240.h5` corresponds to the condition reported as Re = 242 in this study.

## NACA 0018 airfoil wake

Álvaro Moreno Soto (2023). *Dataset of ‘Complete flow characterization from snapshot PIV, fast probes and physics-informed neural networks’*, v1.0.0. Zenodo. Editors, Alejandro Güemes Jiménez and Stefano Discetti. [Dataset](https://doi.org/10.5281/zenodo.10214004) · [Associated article](https://doi.org/10.1016/j.cma.2023.116652) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en).

The study reads `Airfoil2D_PIV.mat` from the source archive `Airfoil2D.zip`. Processing orders the points on the Cartesian grid, converts coordinates and velocities using chord length and sampling interval, and extracts three spatial crops and the prescribed time windows from each recording. These operations affect the analysis arrays only.

## Periodic shear flow

Rudy Morel, Center for Computational Mathematics, Flatiron Institute, generated the two-dimensional periodic shear-flow data. The study uses the corrected **v2.0** test split hosted by Flatiron. [Dataset documentation](https://polymathic-ai.org/the_well/datasets/shear_flow/) · [Version history and citation request](https://users.flatironinstitute.org/~polymathic/data/the_well/datasets/shear_flow/README.md) · [Test data](https://users.flatironinstitute.org/~polymathic/data/the_well/datasets/shear_flow/data/test/).

The Well collection datasheet identifies Flatiron as the distribution host and specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en) in [questions 41–43](https://openreview.net/attachment?id=00Sx577BT3&name=pdf#page=27). This is the collection-level license statement. The [Hugging Face dataset card](https://huggingface.co/datasets/polymathic-ai/shear_flow) describes a separate copy. Use the recorded Flatiron inputs and checksums for reproduction.

The study takes four trajectories per Reynolds number (10,000 and 500,000) at Schmidt number 1, subsamples both spatial axes by four, extracts three 24 × 32 crops, and uses two temporal strides. The predictor applies a fixed unit conversion. Reported errors are converted back to the simulation scale.

- Ruben Ohana et al. (2024). [The Well: A Large-Scale Collection of Diverse Physics Simulations for Machine Learning](https://openreview.net/forum?id=00Sx577BT3). NeurIPS.
- Keaton J. Burns, Geoffrey M. Vasil, Jeffrey S. Oishi, Daniel Lecoanet and Benjamin P. Brown (2020). [Dedalus: A flexible framework for numerical simulations with spectral methods](https://doi.org/10.1103/PhysRevResearch.2.023068). *Physical Review Research* 2, 023068.

## Poseidon incompressible flow families

[Computational and Applied Mathematics Laboratory, ETH Zurich (camlab-ethz)](https://huggingface.co/camlab-ethz). [NS-BB](https://huggingface.co/datasets/camlab-ethz/NS-BB) and [NS-SVS](https://huggingface.co/datasets/camlab-ethz/NS-SVS). Both dataset cards specify [Creative Commons Attribution–NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en).

**The Poseidon material is provided for noncommercial use only.** The license permits sharing and adapting these source data for noncommercial purposes with attribution. The same noncommercial terms apply to the supplied Poseidon data subsets and adaptations. They are separate from the software and the CC BY 4.0 data above. Commercial reuse of material covered by the noncommercial restriction requires separate permission unless an applicable exception permits that use.

Maximilian Herde, Bogdan Raonić, Tobias Rohner, Roger Käppeli, Roberto Molinaro, Emmanuel de Bézenac and Siddhartha Mishra (2024). [Poseidon: Efficient Foundation Models for PDEs](https://doi.org/10.52202/079017-2311). *Advances in Neural Information Processing Systems* 37.

The study uses the last 32 trajectories of `velocity_9.nc` in each family. Pinned revisions are [NS-BB 1f6d97a](https://huggingface.co/datasets/camlab-ethz/NS-BB/tree/1f6d97a34418955c5cbd70df1022323fda984d7e) and [NS-SVS ac9ffc2](https://huggingface.co/datasets/camlab-ethz/NS-SVS/tree/ac9ffc209b65283307bea5c4675d405710c43454). Processing retains both velocity components, omits the passive tracer, transposes spatial axes, and extracts centered 24 × 32 windows at spatial strides 1, 2 and 4 and temporal strides 1 and 2. Conversion to predictor units and normalization are documented in the sampling protocol. Forecasts and coding statistics are computed for this study.

## Fixed-sampling study in v1.2.0

The cropped Poseidon records and the example are supplied for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit the Computational and Applied Mathematics Laboratory, ETH Zurich, the [NS-BB](https://huggingface.co/datasets/camlab-ethz/NS-BB) and [NS-SVS](https://huggingface.co/datasets/camlab-ethz/NS-SVS) contributors and Herde, Raonić, Rohner, Käppeli, Molinaro, de Bézenac and Mishra, [Poseidon: Efficient Foundation Models for PDEs](https://doi.org/10.52202/079017-2311), NeurIPS 2024. Processing selected the two velocity components of 96 trajectories, changed the spatial axis order and subsampled central crops at fixed stride. The example also includes derived forecasts and normalization. Sampling, file revisions and transformations are documented in supplement/multi/. The original archives and their creators retain their respective rights. For all other data see DATA_SOURCES.md in v1.1.0.

Each family contributes 32 original and 16 additional trajectories from the pinned sources above. The additional trajectories are distinct from the 32 calibration trajectories within that family. See supplement/multi/plan.json and the four source records for the exact sample identifiers. The older archive is retained without changes in prior/v1.1.0/.
