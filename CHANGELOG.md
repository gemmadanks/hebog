# Changelog

All notable changes to this project will be documented in this file.

## [0.26.2](https://github.com/gemmadanks/hebog/compare/v0.26.1...v0.26.2) (2026-12-12)


### 🐛 Bug Fixes

* use every Dask worker on clusters of more than five ([#232](https://github.com/gemmadanks/hebog/issues/232)) ([9cc50c4](https://github.com/gemmadanks/hebog/commit/9cc50c4ed7629abe937f7f5b887bf08ff2273f7b))

## [0.26.1](https://github.com/gemmadanks/hebog/compare/v0.26.0...v0.26.1) (2026-11-27)


### ⚡ Performance

* find sources in dense fields faster ([#226](https://github.com/gemmadanks/hebog/issues/226)) ([23c563c](https://github.com/gemmadanks/hebog/commit/23c563ce6e4542b61a8962a23fa101cbfb83d995))
* group extended emission in crowded fields with less repeated work ([#228](https://github.com/gemmadanks/hebog/issues/228)) ([3e966a8](https://github.com/gemmadanks/hebog/commit/3e966a8ebb9ef62edc8ac69bda43dab9f2902859))
* skip a repeated checksum when reading intermediate image planes ([#227](https://github.com/gemmadanks/hebog/issues/227)) ([5fc3c3b](https://github.com/gemmadanks/hebog/commit/5fc3c3bfc4b21e61ecf97017941199570ce36ee3))


### 📚 Documentation

* record the 0.26.0 release check and add the notebook refresh to it ([#222](https://github.com/gemmadanks/hebog/issues/222)) ([ae97098](https://github.com/gemmadanks/hebog/commit/ae970983dc8d4dac795ef81014929067e0ab7117))
* report Hebog's speed against PyBDSF master 6ab4b6e on Dask workers and sparse fields ([#225](https://github.com/gemmadanks/hebog/issues/225)) ([e28f836](https://github.com/gemmadanks/hebog/commit/e28f8360e137d5e73ea47944f821f3a3da705009))


### 📦 Build

* let Hebog install beside Astropy 7.1 and Dask 2026.3 ([#229](https://github.com/gemmadanks/hebog/issues/229)) ([b897557](https://github.com/gemmadanks/hebog/commit/b897557e6d2262fc2e29e93ec2d3a54a7a823943))


### 🧪 Tests

* measure Hebog against PyBDSF master at 6ab4b6e ([#224](https://github.com/gemmadanks/hebog/issues/224)) ([5e5f80c](https://github.com/gemmadanks/hebog/commit/5e5f80cb16f4a4fc4f76f3221e62b13b577cde34))

## [0.26.0](https://github.com/gemmadanks/hebog/compare/v0.25.0...v0.26.0) (2026-11-22)


### ⚠ BREAKING CHANGES

* CompactGaussianFitConfig no longer accepts extension_significance_sigma. Set component_extension_significance_sigma instead.

### 🚀 Features

* let Rapthor run Hebog on worker processes within its memory budget ([#215](https://github.com/gemmadanks/hebog/issues/215)) ([ed7f903](https://github.com/gemmadanks/hebog/commit/ed7f903fda3e5663be84faf5a4f1892cdebb41a9))


### ⚡ Performance

* finish dense sectors sooner ([#216](https://github.com/gemmadanks/hebog/issues/216)) ([069cc7e](https://github.com/gemmadanks/hebog/commit/069cc7e169b33830b59312f176b1779d486278be))
* keep every worker busy while a sector's sources are found ([#217](https://github.com/gemmadanks/hebog/issues/217)) ([95198d5](https://github.com/gemmadanks/hebog/commit/95198d5e054de81820f0f036eaf7b6483f870a67))
* read only the completion records a task's window needs ([#218](https://github.com/gemmadanks/hebog/issues/218)) ([a8734cb](https://github.com/gemmadanks/hebog/commit/a8734cb320cc9a89fd498ed4d9d42b444e876088))


### 🧹 Refactoring

* remove the compact fit's extension significance setting ([#221](https://github.com/gemmadanks/hebog/issues/221)) ([d83a115](https://github.com/gemmadanks/hebog/commit/d83a115a86bb2780382c8e66859658f72d18150c))


### 📚 Documentation

* condense progress and plan pages ([#213](https://github.com/gemmadanks/hebog/issues/213)) ([bc209c1](https://github.com/gemmadanks/hebog/commit/bc209c1c685bd98aced5b3fca04d30825753ed4f))
* make the progress page shorter and easier to read ([bc209c1](https://github.com/gemmadanks/hebog/commit/bc209c1c685bd98aced5b3fca04d30825753ed4f))
* plan to test Rapthor's largest images and measure against current PyBDSF ([#219](https://github.com/gemmadanks/hebog/issues/219)) ([a2fc1c4](https://github.com/gemmadanks/hebog/commit/a2fc1c4f10d8a9b23c719420ea387f90a952c3e7))
* record 0.25.0's shorter floors and the refitted speed projections ([#212](https://github.com/gemmadanks/hebog/issues/212)) ([ee83a67](https://github.com/gemmadanks/hebog/commit/ee83a67c1d5ae3e421cf63920ae4fec3f8a241e0))
* record the decisions and timings for speeding up one sector ([#214](https://github.com/gemmadanks/hebog/issues/214)) ([154f6c5](https://github.com/gemmadanks/hebog/commit/154f6c568316e65d4bbe7a530cde15f6c1a7380d))
* tell Dask users to turn off worker memory pausing ([#210](https://github.com/gemmadanks/hebog/issues/210)) ([9657511](https://github.com/gemmadanks/hebog/commit/9657511b577c4be0a53374c0196e002814d6323b))
* update docs ([#220](https://github.com/gemmadanks/hebog/issues/220)) ([10a65ea](https://github.com/gemmadanks/hebog/commit/10a65eaa4e86be64bac6b537a99d183fcd9735d6))

## [0.25.0](https://github.com/gemmadanks/hebog/compare/v0.24.0...v0.25.0) (2026-11-06)


### 🚀 Features

* project the speed gate to one cluster node and set Hebog's targets ([#204](https://github.com/gemmadanks/hebog/issues/204)) ([423bbab](https://github.com/gemmadanks/hebog/commit/423bbab1139c5436464fd95b38bf6ddb9bfe604c))


### 🐛 Bug Fixes

* keep detections independent of how an image is tiled ([#206](https://github.com/gemmadanks/hebog/issues/206)) ([50e4e6e](https://github.com/gemmadanks/hebog/commit/50e4e6e1d0483aebef137ede7121ce1256bb422f))


### ⚡ Performance

* shorten the longest source-fitting tasks on crowded sectors ([#208](https://github.com/gemmadanks/hebog/issues/208)) ([ee27444](https://github.com/gemmadanks/hebog/commit/ee2744488f5038734626c5774dbd11c8545b0d22))
* split a sector into smaller tiles when more workers are free ([#207](https://github.com/gemmadanks/hebog/issues/207)) ([bf1989a](https://github.com/gemmadanks/hebog/commit/bf1989a16c978c99dc249c04f6a092bf2227a2ec))


### 📚 Documentation

* record that PyBDSF scales past four cores on sparse sectors ([#205](https://github.com/gemmadanks/hebog/issues/205)) ([bd74287](https://github.com/gemmadanks/hebog/commit/bd74287490dc3d3d3ece34b3981fe0a0682976ea))
* record the 0.24.0 release and the dense sector's core sweep ([#202](https://github.com/gemmadanks/hebog/issues/202)) ([48574ff](https://github.com/gemmadanks/hebog/commit/48574ffdd514de8900f6fef7383e49613dbfa594))

## [0.24.0](https://github.com/gemmadanks/hebog/compare/v0.23.0...v0.24.0) (2026-10-23)


### ⚠ BREAKING CHANGES

* Custom performance contracts must use schema 3. Replace maximum_ratio with dense_minimum_sources, dense_maximum_ratio and sparse_maximum_ratio.

### 🚀 Features

* measure source-finder scaling across sparse and dense sectors ([#196](https://github.com/gemmadanks/hebog/issues/196)) ([bee8d4d](https://github.com/gemmadanks/hebog/commit/bee8d4d75821685f7ed5ababd970642d78f81374))


### ⚡ Performance

* hold less memory for the local noise of large images ([#193](https://github.com/gemmadanks/hebog/issues/193)) ([4e82ce0](https://github.com/gemmadanks/hebog/commit/4e82ce01bbb57a487d943888b30aa9a9ea9a1bd2))
* keep every Dask worker busy on sectors up to 5,000 pixels ([#200](https://github.com/gemmadanks/hebog/issues/200)) ([71f6234](https://github.com/gemmadanks/hebog/commit/71f623405ea412af58a0611c05574f87b6c726a5))


### 📚 Documentation

* record the 0.23.0 release ([#195](https://github.com/gemmadanks/hebog/issues/195)) ([fe1e782](https://github.com/gemmadanks/hebog/commit/fe1e782c1d35e7243c964c4cd9ac64eb08c38a0f))
* record the cluster's nodes for the scaling model ([#201](https://github.com/gemmadanks/hebog/issues/201)) ([4fbe855](https://github.com/gemmadanks/hebog/commit/4fbe855fb9bbd180700944828b2e5849e0f52513))
* record the dense sector's full protocol and stage profiles ([#199](https://github.com/gemmadanks/hebog/issues/199)) ([a735049](https://github.com/gemmadanks/hebog/commit/a73504965986e432a45d907c09aed498dfb2f687))
* record the source-count ladder's matched ratios ([#198](https://github.com/gemmadanks/hebog/issues/198)) ([dcc10bb](https://github.com/gemmadanks/hebog/commit/dcc10bbf66092bbceb821704f312bf056ca439de))

## [0.23.0](https://github.com/gemmadanks/hebog/compare/v0.22.0...v0.23.0) (2026-10-20)


### ⚠ BREAKING CHANGES

* RapthorCompatibilityConfig now defaults to profile="continuum" (was "compact"), so find_sector_sources' default products change. Pass profile="compact" for the previous behaviour.

### 🚀 Features

* accept images up to 22,500 pixels a side ([#191](https://github.com/gemmadanks/hebog/issues/191)) ([12bbbfe](https://github.com/gemmadanks/hebog/commit/12bbbfe011b2d88d70d97278fba9ad3f97f1d4ef))
* measure each Hebog profile against known truth in the Rapthor agreement check ([#183](https://github.com/gemmadanks/hebog/issues/183)) ([0768b31](https://github.com/gemmadanks/hebog/commit/0768b315cfa5a8afc54bf9afaf3cac186e7ac0db))
* run the continuum profile for Rapthor by default ([#186](https://github.com/gemmadanks/hebog/issues/186)) ([bcd3c85](https://github.com/gemmadanks/hebog/commit/bcd3c85f418ce49e2a437efccaae54a060b9c1d2))


### 🐛 Bug Fixes

* keep bright extended sources in crowded fields' masks ([#187](https://github.com/gemmadanks/hebog/issues/187)) ([3a6d130](https://github.com/gemmadanks/hebog/commit/3a6d1306c2a3bd893dee3a81b79f69523ca427aa))
* reserve enough memory for finely sampled images ([#190](https://github.com/gemmadanks/hebog/issues/190)) ([8a2623c](https://github.com/gemmadanks/hebog/commit/8a2623c23172c00df339891cfd6c4712085d6e82))
* stop continuum losing real sources in crowded deep fields ([#185](https://github.com/gemmadanks/hebog/issues/185)) ([bd62bc1](https://github.com/gemmadanks/hebog/commit/bd62bc1c1a9f7aaafdd14d2c8d4b513d8f490eec))


### 📚 Documentation

* explain how to withdraw a release and write commits for the changelog ([#178](https://github.com/gemmadanks/hebog/issues/178)) ([f1a0978](https://github.com/gemmadanks/hebog/commit/f1a097818e196d60e842930c4e4a398e63ba056f))
* gate Hebog's speed where PyBDSF is slow and plan scaling one sector ([#188](https://github.com/gemmadanks/hebog/issues/188)) ([23641c8](https://github.com/gemmadanks/hebog/commit/23641c82da6e21f899a68574615799bfe0fd6086))
* install Rapthor's Hebog task from Rapthor's repository, not a patch ([#182](https://github.com/gemmadanks/hebog/issues/182)) ([0e2783b](https://github.com/gemmadanks/hebog/commit/0e2783b4b486b748f36376354f660670c90cacf2))
* keep the noise estimate uncorrected for clipping and require no science to degrade ([#189](https://github.com/gemmadanks/hebog/issues/189)) ([050dcf9](https://github.com/gemmadanks/hebog/commit/050dcf98a4a3e0167ecd10888f4ae03744410571))
* plan a stage profile before scaling one sector across a cluster ([#184](https://github.com/gemmadanks/hebog/issues/184)) ([fd66221](https://github.com/gemmadanks/hebog/commit/fd662217775dbd026f3035efaad39a93c9afcd5c))
* record the 0.22.0 release and the deep-field speed-up ([#177](https://github.com/gemmadanks/hebog/issues/177)) ([50e4599](https://github.com/gemmadanks/hebog/commit/50e459957a467c7d02da0ce6300a6cd2d77e56fb))
* record the 0.23.0 release check ([#192](https://github.com/gemmadanks/hebog/issues/192)) ([44cfd58](https://github.com/gemmadanks/hebog/commit/44cfd585909664265f6db07bbc73ce3a03c8d042))
* simplify PR template ([#179](https://github.com/gemmadanks/hebog/issues/179)) ([032ca90](https://github.com/gemmadanks/hebog/commit/032ca90dc058bfbd719a2a13bca4a51fedc2fd25))


### 🧩 CI

* bump the actions group across 1 directory with 2 updates ([#161](https://github.com/gemmadanks/hebog/issues/161)) ([e99c8da](https://github.com/gemmadanks/hebog/commit/e99c8daf84b54bcd850a88024a216d43fbce18c7))


### 📦 Build

* let Hebog and its Rapthor patch install beside newer releases ([#180](https://github.com/gemmadanks/hebog/issues/180)) ([b223e76](https://github.com/gemmadanks/hebog/commit/b223e76cfd26d2712b7e24a8cc1487bb093007f7))


### 🧪 Tests

* keep temporary files only for failed tests ([#194](https://github.com/gemmadanks/hebog/issues/194)) ([0be63a6](https://github.com/gemmadanks/hebog/commit/0be63a6770c6610ec5583183e36ce5cd0037bb52))

## [0.22.0](https://github.com/gemmadanks/hebog/compare/v0.21.0...v0.22.0) (2026-10-17)


### ⚠ BREAKING CHANGES

* RapthorCompatibilityConfig now defaults to profile="compact", background="zero" (was continuum/estimated), so find_sector_sources' default products change. Pass profile="continuum", background="estimated" for the previous behaviour.

### 🚀 Features

* default the prepared Rapthor patch to compact with a zero background ([#164](https://github.com/gemmadanks/hebog/issues/164)) ([9a3c3b9](https://github.com/gemmadanks/hebog/commit/9a3c3b92bb22422c71f708039ee4ef88b3f67a68))
* estimate an image's source count and size Rapthor's reservation from it ([#166](https://github.com/gemmadanks/hebog/issues/166)) ([9ab3d8b](https://github.com/gemmadanks/hebog/commit/9ab3d8bd173e86f87bfd69032b8b28ce7ac4e1dd))
* gate the source-finding part of Rapthor's step and scope 1.0.0 to its sectors ([#175](https://github.com/gemmadanks/hebog/issues/175)) ([5069629](https://github.com/gemmadanks/hebog/commit/506962987fc1b222a859707a4abf84956621668d))
* measure Rapthor-profile agreement and default the adapter to compact/zero ([#163](https://github.com/gemmadanks/hebog/issues/163)) ([e42b772](https://github.com/gemmadanks/hebog/commit/e42b772136108d5d0234fd752dad96b333d817cf))
* measure Rapthor's filter step against pinned PyBDSF master ([#165](https://github.com/gemmadanks/hebog/issues/165)) ([816aa1c](https://github.com/gemmadanks/hebog/commit/816aa1c3896eb9ec2cd85db7836f199a49cf6bd4))
* prepare native Rapthor source-finding integration ([#162](https://github.com/gemmadanks/hebog/issues/162)) ([2bb0dcf](https://github.com/gemmadanks/hebog/commit/2bb0dcf675055f5f57c24bd34d78180adfe2504d))
* profile one sector across thread and Dask worker counts ([#167](https://github.com/gemmadanks/hebog/issues/167)) ([ce63331](https://github.com/gemmadanks/hebog/commit/ce633313f8c1623bb0e6e0c372c6b61731f5106a))
* screen the filter step on Dask workers and choose the check's profile ([#174](https://github.com/gemmadanks/hebog/issues/174)) ([5069629](https://github.com/gemmadanks/hebog/commit/506962987fc1b222a859707a4abf84956621668d))


### ⚡ Performance

* estimate the background pilot's window batches a square at a time ([#168](https://github.com/gemmadanks/hebog/issues/168)) ([03a571e](https://github.com/gemmadanks/hebog/commit/03a571e09522294608b09c1d8fff697eaa036b61))
* read object rounds a core at a time and keep tasks to their labels ([699da85](https://github.com/gemmadanks/hebog/commit/699da855f7d4f27034f3c5a2239156b1df8ffa18))
* reconcile each tile seam once and index features' components ([699da85](https://github.com/gemmadanks/hebog/commit/699da855f7d4f27034f3c5a2239156b1df8ffa18))


### 🧹 Refactoring

* split the three largest modules along their seams ([699da85](https://github.com/gemmadanks/hebog/commit/699da855f7d4f27034f3c5a2239156b1df8ffa18))


### 📚 Documentation

* record the scaling decisions ([699da85](https://github.com/gemmadanks/hebog/commit/699da855f7d4f27034f3c5a2239156b1df8ffa18))
* record v0.21.0 and update the plan ([#159](https://github.com/gemmadanks/hebog/issues/159)) ([ab62da0](https://github.com/gemmadanks/hebog/commit/ab62da0a45f3a1a8da6ab3bcd38621bcb55d2426))
* rewrite the glossary and correct stale integration and schema claims ([2bb0dcf](https://github.com/gemmadanks/hebog/commit/2bb0dcf675055f5f57c24bd34d78180adfe2504d))


### 🧩 CI

* publish releases to PyPI from 0.22.0 ([#173](https://github.com/gemmadanks/hebog/issues/173)) ([2a07813](https://github.com/gemmadanks/hebog/commit/2a07813b83fd95ea2f2646d7557f8862c81e1d67))


### 🧪 Tests

* spin the profile tests' busy helper on CPU time, not wall time ([#176](https://github.com/gemmadanks/hebog/issues/176)) ([9b7f7dc](https://github.com/gemmadanks/hebog/commit/9b7f7dcd10338de8fc4a276d78bdd20003fee8f3))

## [0.21.0](https://github.com/gemmadanks/hebog/compare/v0.20.0...v0.21.0) (2026-10-12)


### ⚠ BREAKING CHANGES

* Executor.reduce_batches, its three implementations and hebog.executors.reduce_in_canonical_order are removed. map_round requires a requirement. hebog.stages.task_memory is left out of the composition hash, since it decides placement, never a result.

### 🚀 Features

* declare every task's memory and the analysis's own ([#157](https://github.com/gemmadanks/hebog/issues/157)) ([1172b1c](https://github.com/gemmadanks/hebog/commit/1172b1cef97e78be5e9c259c52bb38cd34e20a9d))

## [0.20.0](https://github.com/gemmadanks/hebog/compare/v0.19.0...v0.20.0) (2026-10-11)


### ⚠ BREAKING CHANGES

* the diagnostics product is schema 13 and gains bright_regions and flat_noise_bright_regions; readers refuse schema 12. The scientific composition is phase-5-evidence-bound-public-catalogue-v23.
* SourceFinderRequest is schema 2 and gains flat_noise_image_path; SourceFinderResult is schema 3 and gains flat_noise_rms; PublicSourceFindingProvenance is schema 4 and gains flat_noise_input_sha256; the diagnostics product is schema 12. Readers refuse the earlier versions.
* hebog.adapters.RapthorCompatibilityConfig no longer has rms_box_pixels, bright_source_rms_box_pixels, adaptive_rms_threshold_sigma, estimate_background, use_spatial_rms, use_adaptive_rms, use_multiscale or multiscale_levels.
* hebog.config.CompactGaussianFitConfig no longer has background_model, maximum_background_offset_sigma, association_aperture_radius_sigma or association_aperture_minimum_fixed_beam_model_fraction. hebog.config.CompactDeblendConfig no longer has target_batch_pixels or maximum_batch_pixels, so its positional constructor takes six arguments. hebog.data_models.fitting.AssociationAperturePhotometry and ValidCompactGaussianFit.association_aperture are removed, and GaussianFitDiagnostics no longer admits centroid-constrained-elliptical. hebog.data_models.astrometry.CelestialCompactGaussianFit.flux is removed. hebog.data_models.CrossScaleAssociation no longer has compact_source_ids or relationship and is schema version 3.

### 🚀 Features

* offer PyBDSF's zero mean map as a background setting ([e77df4b](https://github.com/gemmadanks/hebog/commit/e77df4b7d3ef9cb00c91498b0a83098216602db7))
* rapthor profile flat noise ([#151](https://github.com/gemmadanks/hebog/issues/151)) ([e77df4b](https://github.com/gemmadanks/hebog/commit/e77df4b7d3ef9cb00c91498b0a83098216602db7))


### 🐛 Bug Fixes

* estimate chained bright regions in bounded blocks ([#155](https://github.com/gemmadanks/hebog/issues/155)) ([e06204a](https://github.com/gemmadanks/hebog/commit/e06204a81bcf3551b19d02675fdd6b87d9590123))
* read the reference frequency in PyBDSF's order ([a8269b0](https://github.com/gemmadanks/hebog/commit/a8269b067e9872e1f281d65008ffa1bb35d7d7e4))


### 🧹 Refactoring

* move the stage sequence into stages/composition.py ([#147](https://github.com/gemmadanks/hebog/issues/147)) ([9c74f15](https://github.com/gemmadanks/hebog/commit/9c74f15b2a1de5bef90e6eabf3365777312ff837))
* remove the last leftovers of the unused compact lane ([#145](https://github.com/gemmadanks/hebog/issues/145)) ([a05f124](https://github.com/gemmadanks/hebog/commit/a05f1245a173811d9088cda9d3e8ae802d352e77))


### 📚 Documentation

* pin Rapthor and LSMTool and refresh the Rapthor contract ([a8269b0](https://github.com/gemmadanks/hebog/commit/a8269b067e9872e1f281d65008ffa1bb35d7d7e4))
* plan one sector across the cluster with a Dask-native design ([a8269b0](https://github.com/gemmadanks/hebog/commit/a8269b067e9872e1f281d65008ffa1bb35d7d7e4))
* preserve project history in commit messages ([#152](https://github.com/gemmadanks/hebog/issues/152)) ([0ff1fe5](https://github.com/gemmadanks/hebog/commit/0ff1fe52dd1f5e6b9d37a5a9375a71a4862abe11))
* put the Rapthor integration ahead of the size ladder in the plan ([#138](https://github.com/gemmadanks/hebog/issues/138)) ([a27a167](https://github.com/gemmadanks/hebog/commit/a27a167a5ef479fc649b0f7643050a0915026199))
* rapthor contract pins ([#149](https://github.com/gemmadanks/hebog/issues/149)) ([a8269b0](https://github.com/gemmadanks/hebog/commit/a8269b067e9872e1f281d65008ffa1bb35d7d7e4))
* record the zero-mean-map measurement for the Rapthor profile ([e77df4b](https://github.com/gemmadanks/hebog/commit/e77df4b7d3ef9cb00c91498b0a83098216602db7))
* scale Hebog independently of its integrations (ADR-010) ([a8269b0](https://github.com/gemmadanks/hebog/commit/a8269b067e9872e1f281d65008ffa1bb35d7d7e4))
* update site url ([#139](https://github.com/gemmadanks/hebog/issues/139)) ([972940a](https://github.com/gemmadanks/hebog/commit/972940a5abe7c865bbc50335df7e95940c010916))


### 🧩 CI

* group uv Dependabot updates into one pull request ([#142](https://github.com/gemmadanks/hebog/issues/142)) ([432a2e1](https://github.com/gemmadanks/hebog/commit/432a2e1314351bdaed1bac723cad8f76e4e4794a))
* shard portable tests to shorten PR feedback ([#150](https://github.com/gemmadanks/hebog/issues/150)) ([4b7ebf7](https://github.com/gemmadanks/hebog/commit/4b7ebf7062be180314a0329ce5950b00b169ec6e))
* upgrade the pinned uv from 0.9.16 to 0.13.0 ([#148](https://github.com/gemmadanks/hebog/issues/148)) ([78ce62c](https://github.com/gemmadanks/hebog/commit/78ce62c26996238da7245ca30fc4de24c0c82243))


### 📦 Build

* cap the uv build backend below 0.13 ([#146](https://github.com/gemmadanks/hebog/issues/146)) ([ffb762c](https://github.com/gemmadanks/hebog/commit/ffb762cdd3a8a9bb4343872ae31501ec9a67c68d))
* **deps:** update hypothesis, matplotlib, pydantic, pyright and ruff ([#141](https://github.com/gemmadanks/hebog/issues/141)) ([bbce9a6](https://github.com/gemmadanks/hebog/commit/bbce9a69b5dbc812a224826a9758550a71fe14fe))

## [0.19.0](https://github.com/gemmadanks/hebog/compare/v0.18.0...v0.19.0) (2026-10-09)


### ⚠ BREAKING CHANGES

* remove the compact lane find_sources never ran ([#106](https://github.com/gemmadanks/hebog/issues/106))

### 🐛 Bug Fixes

* attach a pixel to its owner only through the owner's support ([#122](https://github.com/gemmadanks/hebog/issues/122)) ([9bd91a1](https://github.com/gemmadanks/hebog/commit/9bd91a10823c4c0360af8879dcfdc85278a05b05))
* bind every identity hash to what decides the result ([#112](https://github.com/gemmadanks/hebog/issues/112)) ([b788c0e](https://github.com/gemmadanks/hebog/commit/b788c0ee54623af99d287e93130c2b1af5a73dc1))
* decide every input refusal before the analysis ([#103](https://github.com/gemmadanks/hebog/issues/103)) ([97b7f2e](https://github.com/gemmadanks/hebog/commit/97b7f2e3367c7b243b497708cf6bd3f2f0c99420))
* give each noise seed an independent realization ([#111](https://github.com/gemmadanks/hebog/issues/111)) ([4b44d9e](https://github.com/gemmadanks/hebog/commit/4b44d9e70271ba2f4bb2f7adc3d4c9ef69932e14))
* keep a joint fit's well-constrained components when one degenerates ([#121](https://github.com/gemmadanks/hebog/issues/121)) ([145f7e5](https://github.com/gemmadanks/hebog/commit/145f7e573c875b17a4a2b48e1f0b7c888c16d40b))
* keep Dask profile worker occupancy at or below one ([#126](https://github.com/gemmadanks/hebog/issues/126)) ([01d9c45](https://github.com/gemmadanks/hebog/commit/01d9c4570ef0567f0284c6e7f77584f42ab6c0ad))
* keep the local-noise floor off extended emission ([#136](https://github.com/gemmadanks/hebog/issues/136)) ([d8fe206](https://github.com/gemmadanks/hebog/commit/d8fe2065e6d5e28daf142c46a668018a6176c199))
* keep the local-noise RMS beside a noise step near the noise there ([#128](https://github.com/gemmadanks/hebog/issues/128)) ([0a33be2](https://github.com/gemmadanks/hebog/commit/0a33be2c2a96f0e1e9c3b3cc54dff5add8677971))
* keep the RMS beside a noise step at the noise there ([#120](https://github.com/gemmadanks/hebog/issues/120)) ([9467914](https://github.com/gemmadanks/hebog/commit/9467914be660d9432af7a6a7d6feb18235884eaa))
* keep the RMS map off zero and blank constant-valued regions ([#109](https://github.com/gemmadanks/hebog/issues/109)) ([29157d2](https://github.com/gemmadanks/hebog/commit/29157d267f2314d8c087e9339da9d545de8d6f82))
* keep whole-pixel beams exact on every platform ([#125](https://github.com/gemmadanks/hebog/issues/125)) ([c2ed1da](https://github.com/gemmadanks/hebog/commit/c2ed1dab8a232bcb582f4f66d6b167a0462157c0))
* match catalogues by position first ([#113](https://github.com/gemmadanks/hebog/issues/113)) ([e38e89d](https://github.com/gemmadanks/hebog/commit/e38e89dd67f425158a892bded6019d4cc353551c))
* one gaussian source row ([#119](https://github.com/gemmadanks/hebog/issues/119)) ([b4be22b](https://github.com/gemmadanks/hebog/commit/b4be22b544640712ea0f25a3e248a77387bfda5a))
* read a header number written with a D exponent ([3b52720](https://github.com/gemmadanks/hebog/commit/3b52720e83bcb3a3d293ed8bb55ec7315e0907cc))
* record Dask profile task times on the driver's clock ([#127](https://github.com/gemmadanks/hebog/issues/127)) ([cd7e5f7](https://github.com/gemmadanks/hebog/commit/cd7e5f73c03e48ee7f2e7ae12c0f411cdcbb6d81))
* refuse a header card that is not a number ([3b52720](https://github.com/gemmadanks/hebog/commit/3b52720e83bcb3a3d293ed8bb55ec7315e0907cc))
* refuse a restoring beam wider than 10 pixels ([#110](https://github.com/gemmadanks/hebog/issues/110)) ([3af734f](https://github.com/gemmadanks/hebog/commit/3af734fd549d74bcfa6570dca3a59fe0dfbd331f))
* refuse malformed header cards ([#101](https://github.com/gemmadanks/hebog/issues/101)) ([3b52720](https://github.com/gemmadanks/hebog/commit/3b52720e83bcb3a3d293ed8bb55ec7315e0907cc))
* restore an owner split by support refinement instead of failing ([#108](https://github.com/gemmadanks/hebog/issues/108)) ([2a22089](https://github.com/gemmadanks/hebog/commit/2a2208964fca37cc2d05a3ceb39cbdc5a1676e6e))
* wait for running tasks after a failure and reclaim staging a killed run left ([#114](https://github.com/gemmadanks/hebog/issues/114)) ([440d3b5](https://github.com/gemmadanks/hebog/commit/440d3b5f3f65323dd68ace8597c6c9e5ef82353d))
* widen the support halo to cover persistence at whole-pixel radii ([#124](https://github.com/gemmadanks/hebog/issues/124)) ([3f00991](https://github.com/gemmadanks/hebog/commit/3f0099149642f308af50e3e0c954b84613ad4700))


### 🧹 Refactoring

* enforce the layering as one table ([#116](https://github.com/gemmadanks/hebog/issues/116)) ([4568fa6](https://github.com/gemmadanks/hebog/commit/4568fa6b56ec1687757d7f3cafda09c140c1b463))
* remove the compact lane find_sources never ran ([#106](https://github.com/gemmadanks/hebog/issues/106)) ([49f82c3](https://github.com/gemmadanks/hebog/commit/49f82c3634e2502b01f60b4460b0b7b908c3863f))
* remove the support components no round reads ([#123](https://github.com/gemmadanks/hebog/issues/123)) ([e0046ea](https://github.com/gemmadanks/hebog/commit/e0046eaa98828621304b1276c5678b9231120ba8))


### 📚 Documentation

* add FAQs and update documentation ([#129](https://github.com/gemmadanks/hebog/issues/129)) ([4855398](https://github.com/gemmadanks/hebog/commit/485539831fd26688966955b0dfc1631bcb7e4c5d))
* condense the developer guide and add a progress page ([#118](https://github.com/gemmadanks/hebog/issues/118)) ([d67fdec](https://github.com/gemmadanks/hebog/commit/d67fdec0840fb808d63b5b96f7e96735d6b65cc8))
* record decisions on the review tasks ([#104](https://github.com/gemmadanks/hebog/issues/104)) ([5a028bf](https://github.com/gemmadanks/hebog/commit/5a028bf26b3b80bd1136926e37148798de7f884d))
* record repair decisions ([#117](https://github.com/gemmadanks/hebog/issues/117)) ([d585832](https://github.com/gemmadanks/hebog/commit/d5858325729fe31c93ddebb34af771c7cdd60083))
* record the 0.19.0 release check ([#137](https://github.com/gemmadanks/hebog/issues/137)) ([2c913ea](https://github.com/gemmadanks/hebog/commit/2c913ead01ad3b676fd1ba5a28bade6b84accaa9))
* release 0.19.0 check ([#135](https://github.com/gemmadanks/hebog/issues/135)) ([45e14c3](https://github.com/gemmadanks/hebog/commit/45e14c3698afea507d78a0c9c085a65441acebd4))


### 📦 Build

* declare dependency floors that CI installs and tests ([#115](https://github.com/gemmadanks/hebog/issues/115)) ([6f9b1dc](https://github.com/gemmadanks/hebog/commit/6f9b1dcf882a69255260b12c11fafaa28f27bec9))


### 🧪 Tests

* check the public finder against PyBDSF and under every executor ([#105](https://github.com/gemmadanks/hebog/issues/105)) ([d2e1852](https://github.com/gemmadanks/hebog/commit/d2e1852022b72a0dc05983c1d2820eeea0e4b001))
* run every test ([#107](https://github.com/gemmadanks/hebog/issues/107)) ([3912b99](https://github.com/gemmadanks/hebog/commit/3912b99693992d0c8f5aaf67c8740797e434d7f8))

## [0.18.0](https://github.com/gemmadanks/hebog/compare/v0.17.0...v0.18.0) (2026-10-05)


### 🚀 Features

* attribute a traced peak to passes, tasks and call sites ([020f035](https://github.com/gemmadanks/hebog/commit/020f035f2c9808a68e8b7b1f1096c44b53f487b3))
* dask driver diagnosis ([#84](https://github.com/gemmadanks/hebog/issues/84)) ([020f035](https://github.com/gemmadanks/hebog/commit/020f035f2c9808a68e8b7b1f1096c44b53f487b3))
* profile a run's stages under Dask ([020f035](https://github.com/gemmadanks/hebog/commit/020f035f2c9808a68e8b7b1f1096c44b53f487b3))
* raise the public envelope to 15,402 pixels ([#82](https://github.com/gemmadanks/hebog/issues/82)) ([d282466](https://github.com/gemmadanks/hebog/commit/d2824660289f5a3fcd2752c901a00b4e7c102789))


### 🐛 Bug Fixes

* bound the loop search's memory in large crowded features ([#93](https://github.com/gemmadanks/hebog/issues/93)) ([22deb79](https://github.com/gemmadanks/hebog/commit/22deb797cab2c19e515dddec8987848c8d8d9558))
* crowded field adequacy ([#90](https://github.com/gemmadanks/hebog/issues/90)) ([0bfd82e](https://github.com/gemmadanks/hebog/commit/0bfd82e43c300f237ee464735858c5f5a690b6c9))
* fit a crowded field island by island instead of deferring it ([#87](https://github.com/gemmadanks/hebog/issues/87)) ([2e2f618](https://github.com/gemmadanks/hebog/commit/2e2f6189b1fd319d74440a2fe618abb740b8b84f))
* give a compact source beside a much brighter one its own component ([#92](https://github.com/gemmadanks/hebog/issues/92)) ([b2ccf99](https://github.com/gemmadanks/hebog/commit/b2ccf9959f990deb4ffa112d1e49ba170cfb5ea9))
* identify benchmark runs by the checkout they started from ([#85](https://github.com/gemmadanks/hebog/issues/85)) ([a9a4aa4](https://github.com/gemmadanks/hebog/commit/a9a4aa406db7f37b8a0d54ff13a9dbf7eeb897c9))
* key cached PyBDSF references by the code their worker runs ([#88](https://github.com/gemmadanks/hebog/issues/88)) ([9f3633f](https://github.com/gemmadanks/hebog/commit/9f3633f76ef18fb7ae7f986c830fcad121ae8504))
* measure crowded fields instead of refusing them ([#86](https://github.com/gemmadanks/hebog/issues/86)) ([4bdd19e](https://github.com/gemmadanks/hebog/commit/4bdd19efc3a8b08c825b82ac2d531ddcaa19685b))
* publish a fitted source whose aperture sums below zero ([#94](https://github.com/gemmadanks/hebog/issues/94)) ([ad81965](https://github.com/gemmadanks/hebog/commit/ad819653270e42d67eec020a8a83fa0c7af746bb))
* publish emptied owners ([#95](https://github.com/gemmadanks/hebog/issues/95)) ([9edc975](https://github.com/gemmadanks/hebog/commit/9edc97538e638917ac49531e78915f01c4962c09))
* stop chance loops and one missed source from merging crowded fields ([#91](https://github.com/gemmadanks/hebog/issues/91)) ([56366a3](https://github.com/gemmadanks/hebog/commit/56366a30d22b840557de8840e010242570bb15bb))


### ⚡ Performance

* bound generation publication's validation reads ([020f035](https://github.com/gemmadanks/hebog/commit/020f035f2c9808a68e8b7b1f1096c44b53f487b3))
* stop Dask tasks carrying image-sized manifests ([020f035](https://github.com/gemmadanks/hebog/commit/020f035f2c9808a68e8b7b1f1096c44b53f487b3))


### 🧹 Refactoring

* move catalogue rows out of the composition records ([#89](https://github.com/gemmadanks/hebog/issues/89)) ([a837ba6](https://github.com/gemmadanks/hebog/commit/a837ba64c207dfa721c1c504ca57101d85e0147a))


### 📚 Documentation

* plan review tasks ([#97](https://github.com/gemmadanks/hebog/issues/97)) ([6d07231](https://github.com/gemmadanks/hebog/commit/6d0723168d209a406eab2b4c1ccf6ebb4c54476a))
* plan review tasks ([#99](https://github.com/gemmadanks/hebog/issues/99)) ([65ec1d0](https://github.com/gemmadanks/hebog/commit/65ec1d089595b0f4a169f822ba13415cd8f70242))
* update documentation ([#96](https://github.com/gemmadanks/hebog/issues/96)) ([5ff636f](https://github.com/gemmadanks/hebog/commit/5ff636f4c5c50ac14b4e15b02fa54d6e816df4a2))
* update the crowded-field counts in the release status ([#98](https://github.com/gemmadanks/hebog/issues/98)) ([aea724c](https://github.com/gemmadanks/hebog/commit/aea724c1f8c87d1dde972944a9d119be32e8848d))

## [0.17.0](https://github.com/gemmadanks/hebog/compare/v0.16.0...v0.17.0) (2026-09-28)


### ⚠ BREAKING CHANGES

* define the input header contract ([#80](https://github.com/gemmadanks/hebog/issues/80))

### 🚀 Features

* define the input header contract ([#80](https://github.com/gemmadanks/hebog/issues/80)) ([18184b6](https://github.com/gemmadanks/hebog/commit/18184b633a2fc048c618b323fdcbb0dbf876a1b7))


### 🐛 Bug Fixes

* serialize FFT convolutions across threads on Windows ([75ac72c](https://github.com/gemmadanks/hebog/commit/75ac72c41b0d611f75d18cf1eeb6985963ea760b))


### 📚 Documentation

* make the code review guide an author self-review that fixes findings ([bc5b511](https://github.com/gemmadanks/hebog/commit/bc5b51104320a365d26d56281ce168551495db60))

## [0.16.0](https://github.com/gemmadanks/hebog/compare/v0.15.0...v0.16.0) (2026-09-28)


### 🚀 Features

* raise the public envelope to 10,000 pixels ([#78](https://github.com/gemmadanks/hebog/issues/78)) ([84632b9](https://github.com/gemmadanks/hebog/commit/84632b9fe9a693baf9e5dfdfd7a9e88fd0472682))

## [0.15.0](https://github.com/gemmadanks/hebog/compare/v0.14.1...v0.15.0) (2026-09-27)


### 🚀 Features

* add the 10,000-pixel tier anchor and record the wide-object paths ([#76](https://github.com/gemmadanks/hebog/issues/76)) ([7eb65c7](https://github.com/gemmadanks/hebog/commit/7eb65c7994d3bdd41f442f7a8321c0be88ef32b1))

## [0.14.1](https://github.com/gemmadanks/hebog/compare/v0.14.0...v0.14.1) (2026-09-27)


### ⚡ Performance

* derive each fit parent's support on the cores, not through the driver ([e8422a9](https://github.com/gemmadanks/hebog/commit/e8422a93ad3570effed74273cd642990e8479a3f))
* reduce zarr read overhead ([#74](https://github.com/gemmadanks/hebog/issues/74)) ([e8422a9](https://github.com/gemmadanks/hebog/commit/e8422a93ad3570effed74273cd642990e8479a3f))
* validate chunks on read and cache store metadata for the sink's lifetime ([e8422a9](https://github.com/gemmadanks/hebog/commit/e8422a93ad3570effed74273cd642990e8479a3f))


### 📚 Documentation

* align ADR-008 with the composition as built and the project goals ([e8422a9](https://github.com/gemmadanks/hebog/commit/e8422a93ad3570effed74273cd642990e8479a3f))

## [0.14.0](https://github.com/gemmadanks/hebog/compare/v0.13.0...v0.14.0) (2026-09-26)


### 🚀 Features

* measure the traced-allocation peak reproducibly ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* reconcile and measure detection islands in their own round ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))


### 🐛 Bug Fixes

* assign a wide support component from its cores ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* assign support components in the cores that hold them ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* batch every object read under one bounded rule ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* decide a wide feature's hierarchy overlaps in its cores ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* decide a wide owner's connectivity from its cores ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* describe a deferred fit parent's components from its cores ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* fail the fit stage when a component goes undescribed ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* keep deblended component pixels off the driver ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* measure a segment wider than the read budget from its cores ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* measure an island wider than the read budget from its cores ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* prepare every traced-peak input before tracing ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* publish a deferred deblend parent without reading it ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* read a wide publication owner alone and count it ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* reject unknown owners in the public measurement projection ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* require core-shaped scale masks before publication ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))


### ⚡ Performance

* remove image sized arrays ([#72](https://github.com/gemmadanks/hebog/issues/72)) ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))


### 🧹 Refactoring

* measure component records and owner noise in their passes ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* stop holding image-sized planes in the driver ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))


### 📚 Documentation

* attribute the forced-budget slowdown to window reads ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))


### 🧩 CI

* run the coverage recipe in parallel ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))
* run the unit suite in parallel in test-unit and pre-commit ([f439896](https://github.com/gemmadanks/hebog/commit/f439896888e95ed0f82744ae06d1dcfe32e0559e))

## [0.13.0](https://github.com/gemmadanks/hebog/compare/v0.12.0...v0.13.0) (2026-09-25)


### ⚠ BREAKING CHANGES

* run the public detection pass through tiled stages
* drop two publication refinements nothing read
* make the support pass tile-native
* deblend every parent in its own window
* fit every parent in its own context window
* group each support feature in its own window
* reduce the source hierarchy's overlaps from tiles
* describe the scale features from records, not their planes
* publish the catalogue's source planes from tiles
* measure each catalogue row in its own window
* publish E_RA as a great-circle angle, as PyBDSF and Rapthor expect

### 🚀 Features

* converge detection pass onto tiled stages ([#70](https://github.com/gemmadanks/hebog/issues/70)) ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* deblend every parent in its own window ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* describe the scale features from records, not their planes ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* fit every parent in its own context window ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* group each support feature in its own window ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* make the support pass tile-native ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* measure each catalogue row in its own window ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* publish the catalogue's source planes from tiles ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* publish the summed fitted component flux as the source Total_flux ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* raise the public image envelope to 3,000 pixels ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* reconcile pass C's global support reductions per tile ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* reduce the source hierarchy's overlaps from tiles ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* run the public detection pass through tiled stages ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))


### 🐛 Bug Fixes

* keep recovered support across a core edge, and bind what produced it ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* let the ladder test know about the 4,096-pixel rung ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* publish E_RA as a great-circle angle, as PyBDSF and Rapthor expect ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* read the planes the multiscale pass actually publishes ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))


### ⚡ Performance

* batch local-noise cells so a halo is filtered once, not per cell block ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* batch object rows so a plane is decoded once, not once per sixteen ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* batch the local-RMS reads and derive the validity masks ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* convert a batch of row coordinates, not one per segment ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* describe labels in one pass and stop the store rewriting metadata ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* query only the seeds' reachable band for nearest owners ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* transform a batch of moment centroids, not one per segment ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* transform a batch of positions, not one source at a time ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))


### 🧹 Refactoring

* build the component records once, from their own windows ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* drop the support-stage planes nothing reads ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* drop two publication refinements nothing read ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* give image bounds their own centre ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* separate each catalogue row from the plane around it ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* separate the association's pixel facts from its decision ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* separate the catalogue's one global step ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* stop the catalogue builder holding planes it never measures ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* stream the public RMS product from its store ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))


### 📚 Documentation

* record the object pass's rounds before building them ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* retire the fit-context dilation as a bottleneck target ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* separate user and developer guides and compare Hebog with other finders ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))
* set the binding Total_flux limits from PyBDSF parity ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))


### 🧪 Tests

* measure past one tile, and correct a memory extrapolation ([162f15e](https://github.com/gemmadanks/hebog/commit/162f15efa4ceabd3f5332f85d0ec90c2206994f5))

## [0.12.0](https://github.com/gemmadanks/hebog/compare/v0.11.0...v0.12.0) (2026-09-18)


### 🚀 Features

* add executor contract for every policy ([#68](https://github.com/gemmadanks/hebog/issues/68)) ([719f645](https://github.com/gemmadanks/hebog/commit/719f6455d0bbde819bef8bbae607946374b7af6f))
* complete the executor contract for every policy ([719f645](https://github.com/gemmadanks/hebog/commit/719f6455d0bbde819bef8bbae607946374b7af6f))


### 📚 Documentation

* propose the tile-native continuum composition ([719f645](https://github.com/gemmadanks/hebog/commit/719f6455d0bbde819bef8bbae607946374b7af6f))

## [0.11.0](https://github.com/gemmadanks/hebog/compare/v0.10.1...v0.11.0) (2026-09-18)


### 🚀 Features

* measure component calibration over the whole population ([#66](https://github.com/gemmadanks/hebog/issues/66)) ([17b4877](https://github.com/gemmadanks/hebog/commit/17b4877117e2d641b9cbce3b87db8d886cb7429a))

## [0.10.1](https://github.com/gemmadanks/hebog/compare/v0.10.0...v0.10.1) (2026-09-18)


### ⚡ Performance

* bounded component scans ([#64](https://github.com/gemmadanks/hebog/issues/64)) ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))
* carry excluded background samples as NaN ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))
* convert one tangent-plane sample set at a time ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))
* group labelled pixels once for multiscale scale features ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))
* measure each segment in its own window ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))
* validate and open an image once per source ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))
* window owner connectivity and catalogue local RMS ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))
* window segment moments and component geometry ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))


### 🧹 Refactoring

* give label windows one typed home ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))


### 📚 Documentation

* close the M1 performance rows and re-aim the bias row ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))
* record the bounded-scan evidence ([b600906](https://github.com/gemmadanks/hebog/commit/b60090641304e266645ef6bed57a6127d50022c0))

## [0.10.0](https://github.com/gemmadanks/hebog/compare/v0.9.0...v0.10.0) (2026-09-17)


### 🚀 Features

* complete execution profile ([#62](https://github.com/gemmadanks/hebog/issues/62)) ([582a78b](https://github.com/gemmadanks/hebog/commit/582a78bdb1280cf4909ee8354116bc018241e515))

## [0.9.0](https://github.com/gemmadanks/hebog/compare/v0.8.0...v0.9.0) (2026-09-17)


### ⚠ BREAKING CHANGES

* remove closed phase-campaign tooling
* remove the remaining campaign validation modules
* replace phase names with descriptive stage names

### 🚀 Features

* add quick benchmark ([#60](https://github.com/gemmadanks/hebog/issues/60)) ([e33f326](https://github.com/gemmadanks/hebog/commit/e33f326b8e10a8f27262d93c1151615cdc71c90f))


### 🧹 Refactoring

* remove closed phase-campaign tooling ([e33f326](https://github.com/gemmadanks/hebog/commit/e33f326b8e10a8f27262d93c1151615cdc71c90f))
* remove the remaining campaign validation modules ([e33f326](https://github.com/gemmadanks/hebog/commit/e33f326b8e10a8f27262d93c1151615cdc71c90f))
* replace phase names with descriptive stage names ([e33f326](https://github.com/gemmadanks/hebog/commit/e33f326b8e10a8f27262d93c1151615cdc71c90f))

## [0.8.0](https://github.com/gemmadanks/hebog/compare/v0.7.0...v0.8.0) (2026-09-16)


### 🚀 Features

* explicit image metadata ([#59](https://github.com/gemmadanks/hebog/issues/59)) ([25377d1](https://github.com/gemmadanks/hebog/commit/25377d1bd1013ca25516f7d2fd1b618b92683e9b))


### 🐛 Bug Fixes

* fit Gaussian components with diagonal weighting ([25377d1](https://github.com/gemmadanks/hebog/commit/25377d1bd1013ca25516f7d2fd1b618b92683e9b))


### 📚 Documentation

* re-baseline the plan toward a demonstrated 1.0.0 ([25377d1](https://github.com/gemmadanks/hebog/commit/25377d1bd1013ca25516f7d2fd1b618b92683e9b))
* replace the README diagram with a list that renders on PyPI ([#57](https://github.com/gemmadanks/hebog/issues/57)) ([405f26b](https://github.com/gemmadanks/hebog/commit/405f26b4f35f2aec6c32c78f8f6e950e99494005))


### 🧪 Tests

* add a quick fixed-case science regression check ([25377d1](https://github.com/gemmadanks/hebog/commit/25377d1bd1013ca25516f7d2fd1b618b92683e9b))

## [0.7.0](https://github.com/gemmadanks/hebog/compare/v0.6.0...v0.7.0) (2026-09-16)


### ⚠ BREAKING CHANGES

* expose the public continuum source finder
* add configurable continuum source finding and validation ([#49](https://github.com/gemmadanks/hebog/issues/49))

### 🚀 Features

* accept FK5 J2000 images and harden the public finder boundary ([e4459b1](https://github.com/gemmadanks/hebog/commit/e4459b111452582315919de44ced34de8044307f))
* add configurable continuum source finding and validation ([#49](https://github.com/gemmadanks/hebog/issues/49)) ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))
* add multi-scale detection, persistent source association, and source-owned measurements ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))
* expose the public continuum source finder ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))
* publish versioned catalogue, RMS, mask, and diagnostics products ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))


### 🐛 Bug Fixes

* bind relative request paths before Dask execution ([e4459b1](https://github.com/gemmadanks/hebog/commit/e4459b111452582315919de44ced34de8044307f))
* correct background refinement, Gaussian validation, and catalogue measurement semantics ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))
* stop repeated FITS header warnings in notebook refreshes ([e4459b1](https://github.com/gemmadanks/hebog/commit/e4459b111452582315919de44ced34de8044307f))


### ⚡ Performance

* bound execution resources and accelerate product publication ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))


### 🧹 Refactoring

* detach source finding from campaign validation ([#52](https://github.com/gemmadanks/hebog/issues/52)) ([9537b11](https://github.com/gemmadanks/hebog/commit/9537b112948d543bca836f9f34882b7b53c1b057))
* move combined Rapthor product publication into adapters ([e4459b1](https://github.com/gemmadanks/hebog/commit/e4459b111452582315919de44ced34de8044307f))


### 📚 Documentation

* document the public API, outputs, limitations, notebooks, and experimental release status ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))
* update README ([e4459b1](https://github.com/gemmadanks/hebog/commit/e4459b111452582315919de44ced34de8044307f))


### 🧩 CI

* publish releases to TestPyPI instead of PyPI ([#56](https://github.com/gemmadanks/hebog/issues/56)) ([0208686](https://github.com/gemmadanks/hebog/commit/0208686c8ee0e749ff0079266341fab01d928371))
* streamline supported-platform testing and automate trusted PyPI publishing ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))


### 🧪 Tests

* add frozen scientific comparisons, qualification gates, and portable regression coverage ([4babf0b](https://github.com/gemmadanks/hebog/commit/4babf0baaf5609e72764183e543df84ec6be09e0))

## [0.6.0](https://github.com/gemmadanks/hebog/compare/v0.5.0...v0.6.0) (2026-08-05)


### 🚀 Features

* add bounded correlated Gaussian fitting ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* add compact moment measurements ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* add explainable campaign evidence ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* add Hebog campaign runner ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* add paired PyBDSF campaign runner ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* calibrate compact fits for correlated noise ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* complete Phase 4 compact source catalogues ([#42](https://github.com/gemmadanks/hebog/issues/42)) ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* fit compact Gaussian components ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* improve compact association photometry ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* improve compact source positions ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* materialize compact Rapthor catalogues ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* transform compact fits to sky coordinates ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))


### 🐛 Bug Fixes

* correct truncated edge centroids ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* keep compact deblends fit-capable ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* preserve paired blend geometry ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* recover bounded edge fits ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* recover flux from rotated compact blends ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* require high-confidence source extension ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))


### ⚡ Performance

* accelerate compact catalogue fitting ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))


### 📚 Documentation

* plan compact-science stabilization ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))


### 📦 Build

* **deps:** update dependencies ([#44](https://github.com/gemmadanks/hebog/issues/44)) ([8477f76](https://github.com/gemmadanks/hebog/commit/8477f769ae3dbd3a8925a6ae661143010d11daaf))
* **deps:** update uv-build requirement ([#37](https://github.com/gemmadanks/hebog/issues/37)) ([e7f6046](https://github.com/gemmadanks/hebog/commit/e7f6046dd18452e6fe1022420f1e4730fdbb8d23))


### 🧪 Tests

* cover correlated edge recovery ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))
* parallelize scientific campaign replay ([b7fe3f9](https://github.com/gemmadanks/hebog/commit/b7fe3f9abd6a4ff89e6350371435ccf8c15fafae))

## [0.5.0](https://github.com/gemmadanks/hebog/compare/v0.4.0...v0.5.0) (2026-08-02)


### 🚀 Features

* compare connected island topology ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* complete phase 3 compact source detection ([#35](https://github.com/gemmadanks/hebog/issues/35)) ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* deblend compact islands ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* publish compact detection products ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* qualify Phase 3 compact detection ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* reconcile connected islands ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* threshold bounded source tiles ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))


### 📚 Documentation

* add Phase 3 source-finding demo ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* explain current implementation status ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* keep source-finding demo current ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* prepare Phase 3 delivery plan ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))
* record Phase 3 scientific approval ([15a9bbf](https://github.com/gemmadanks/hebog/commit/15a9bbf1a0ab416b6d7bbbba06c62fa378f9cea8))

## [0.4.0](https://github.com/gemmadanks/hebog/compare/v0.3.0...v0.4.0) (2026-08-01)


### 🚀 Features

* add background and RMS statistics ([#33](https://github.com/gemmadanks/hebog/issues/33)) ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))
* add robust RMS window statistics ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))
* estimate bounded background grids ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))
* refine RMS near bright sources ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))


### 🐛 Bug Fixes

* accept WSClean image units ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))


### 🧹 Refactoring

* simplify background RMS requests ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))


### 📚 Documentation

* record Phase 2 release readiness ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))


### 📦 Build

* **deps:** bump hypothesis from 6.156.7 to 6.163.0 ([#27](https://github.com/gemmadanks/hebog/issues/27)) ([2b6c365](https://github.com/gemmadanks/hebog/commit/2b6c3654af3798eced8c086db19f7238342563a0))
* **deps:** bump ruff from 0.15.22 to 0.16.0 ([#23](https://github.com/gemmadanks/hebog/issues/23)) ([79d568d](https://github.com/gemmadanks/hebog/commit/79d568dc0e310d2ca0aaa9cb10bf25495cec2f80))


### 🧪 Tests

* compare source-free RMS pixels ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))
* cover WSClean unit aliases ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))
* qualify background RMS estimation ([d39a749](https://github.com/gemmadanks/hebog/commit/d39a749b55d0d2357c3c08c08f68300bee44661b))

## [0.3.0](https://github.com/gemmadanks/hebog/compare/v0.2.0...v0.3.0) (2026-08-01)


### 🚀 Features

* add bounded FITS image reads ([539f623](https://github.com/gemmadanks/hebog/commit/539f62368074f17d2fc1a3c2723213ef6bf22e1d))
* add deterministic image partitions ([539f623](https://github.com/gemmadanks/hebog/commit/539f62368074f17d2fc1a3c2723213ef6bf22e1d))
* add infrastructure for i/o ([#32](https://github.com/gemmadanks/hebog/issues/32)) ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* add Phase 1 FITS and partitioning foundations ([#31](https://github.com/gemmadanks/hebog/issues/31)) ([539f623](https://github.com/gemmadanks/hebog/commit/539f62368074f17d2fc1a3c2723213ef6bf22e1d))
* add retryable product chunks ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* complete phase 0 technical closure and scientific pre-review ([#29](https://github.com/gemmadanks/hebog/issues/29)) ([d76152f](https://github.com/gemmadanks/hebog/commit/d76152fcb9519a0b90bd0a8adc172b19d60d115a))
* define deterministic source ownership ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* define source catalogue and result schemas ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* isolate the Rapthor source-finding contract ([d76152f](https://github.com/gemmadanks/hebog/commit/d76152fcb9519a0b90bd0a8adc172b19d60d115a))
* materialize versioned source-finding products ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* publish validated Zarr generations ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* require Python 3.12 for Zarr 3.2 ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* stream completed Zarr products ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* use Zarr as the sole storage backend ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* validate FITS beam and sky coordinates ([539f623](https://github.com/gemmadanks/hebog/commit/539f62368074f17d2fc1a3c2723213ef6bf22e1d))


### 🐛 Bug Fixes

* correct the PyBDSF reference baselines ([d76152f](https://github.com/gemmadanks/hebog/commit/d76152fcb9519a0b90bd0a8adc172b19d60d115a))
* restore cross-platform validation ([539f623](https://github.com/gemmadanks/hebog/commit/539f62368074f17d2fc1a3c2723213ef6bf22e1d))


### ⚡ Performance

* add Phase 1 I/O measurements ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))


### 📚 Documentation

* add intermediate storage decision gate ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))
* add the Phase 0 scientific pre-review ([d76152f](https://github.com/gemmadanks/hebog/commit/d76152fcb9519a0b90bd0a8adc172b19d60d115a))
* enforce TDD and patch coverage ([806f886](https://github.com/gemmadanks/hebog/commit/806f8865cdde0cdb842b8a13f5da5fcffa70eac7))
* order phase 0 closure work ([d76152f](https://github.com/gemmadanks/hebog/commit/d76152fcb9519a0b90bd0a8adc172b19d60d115a))
* prefer established libraries over custom code ([cac66ae](https://github.com/gemmadanks/hebog/commit/cac66aecc3547e281b03e733d27d3e74abd79979))


### 🧩 CI

* bump actions/setup-python from 6 to 7 in the actions group ([#11](https://github.com/gemmadanks/hebog/issues/11)) ([71e317e](https://github.com/gemmadanks/hebog/commit/71e317e09a5ac1180904e70588aa5827ef9fb480))


### 📦 Build

* **deps:** bump astropy from 7.2.2 to 8.0.1 ([#13](https://github.com/gemmadanks/hebog/issues/13)) ([4d3e98b](https://github.com/gemmadanks/hebog/commit/4d3e98b72ce374635b7247a0cba7309c59e3a951))
* **deps:** bump marimo from 0.23.14 to 0.23.15 ([#21](https://github.com/gemmadanks/hebog/issues/21)) ([e2573ff](https://github.com/gemmadanks/hebog/commit/e2573ff5edddb5d82fe3ec509429a67d0bfe06a7))
* **deps:** bump pre-commit from 4.6.0 to 4.6.1 ([#18](https://github.com/gemmadanks/hebog/issues/18)) ([df79668](https://github.com/gemmadanks/hebog/commit/df7966865adf978875b2d1d224b65b18de840073))
* **deps:** update dask[array,distributed] requirement ([#14](https://github.com/gemmadanks/hebog/issues/14)) ([30ad907](https://github.com/gemmadanks/hebog/commit/30ad90758b611b2e14e73dccadebe2a230781fc8))
* **deps:** update uv-build requirement ([#12](https://github.com/gemmadanks/hebog/issues/12)) ([4b58eb6](https://github.com/gemmadanks/hebog/commit/4b58eb6237d91ab68ccebfb9ebf263ea374addd4))
* **deps:** update uv-build requirement ([#28](https://github.com/gemmadanks/hebog/issues/28)) ([38dfe2d](https://github.com/gemmadanks/hebog/commit/38dfe2daf83ec4786d6a32879573b0ce9f78c937))


### 🧪 Tests

* cover source-finding validation errors ([806f886](https://github.com/gemmadanks/hebog/commit/806f8865cdde0cdb842b8a13f5da5fcffa70eac7))
* cover source-finding validation errors ([#30](https://github.com/gemmadanks/hebog/issues/30)) ([806f886](https://github.com/gemmadanks/hebog/commit/806f8865cdde0cdb842b8a13f5da5fcffa70eac7))

## [0.2.0](https://github.com/gemmadanks/hebog/compare/v0.1.0...v0.2.0) (2026-07-19)


### 🚀 Features

* add baseline comparison ([#9](https://github.com/gemmadanks/hebog/issues/9)) ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* add deterministic validation datasets ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* add initial project scaffolding ([4e7a7b9](https://github.com/gemmadanks/hebog/commit/4e7a7b9b1558960930dc029809393bda259692da))
* add reproducible PyBDSF baselines ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* add scientific comparison reports ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* add versioned evidence records ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))


### 🐛 Bug Fixes

* add test-first strategy ([#7](https://github.com/gemmadanks/hebog/issues/7)) ([b5d0e8d](https://github.com/gemmadanks/hebog/commit/b5d0e8d43a79871088b002b5581c1445b7bfca68))
* keep public imports scheduler-free ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* refresh reference product checksums ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* verify PyBDSF build image ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))


### ⚡ Performance

* add one-tile overhead probe ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* record phase zero baseline evidence ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))


### 📚 Documentation

* add domain language and ADRs to plan ([9ab6b60](https://github.com/gemmadanks/hebog/commit/9ab6b6068aa515885b29bbbe54d1b96feb7965ff))
* complete phase zero technical record ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* define initial Rapthor source-finding contract ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* define large-image scalability architecture ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* define local commit workflow ([9ab6b60](https://github.com/gemmadanks/hebog/commit/9ab6b6068aa515885b29bbbe54d1b96feb7965ff))
* define native acceleration decision gates ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* isolate compatibility schemas ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* make performance goals size-stratified ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* require dual PyBDSF performance baselines ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* update plan ([#8](https://github.com/gemmadanks/hebog/issues/8)) ([9ab6b60](https://github.com/gemmadanks/hebog/commit/9ab6b6068aa515885b29bbbe54d1b96feb7965ff))


### 📦 Build

* **deps:** bump mkdocs-material from 9.7.6 to 9.7.7 ([#2](https://github.com/gemmadanks/hebog/issues/2)) ([05684f1](https://github.com/gemmadanks/hebog/commit/05684f11b8a4866aa34e52b7cd4b7b4707f57d47))
* **deps:** bump pyright from 1.1.410 to 1.1.411 ([#4](https://github.com/gemmadanks/hebog/issues/4)) ([6109cfb](https://github.com/gemmadanks/hebog/commit/6109cfb09e083e768d0c7c83f76109ad98e2239a))
* **deps:** bump ruff from 0.15.17 to 0.15.22 ([#3](https://github.com/gemmadanks/hebog/issues/3)) ([8f33dc5](https://github.com/gemmadanks/hebog/commit/8f33dc51937f11e24f06281c87c2af504a36a0fc))
* enforce maintainability and reuse gates ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))


### 🧪 Tests

* freeze phase zero delivery gates ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* freeze PyBDSF reference products ([e121f8f](https://github.com/gemmadanks/hebog/commit/e121f8f5cedea72f68624776f14968f84c7d0b5d))
* remove hardcoded version from CLI test ([#10](https://github.com/gemmadanks/hebog/issues/10)) ([e13584b](https://github.com/gemmadanks/hebog/commit/e13584b7772b7bb5cc2b7599a85c094e3b17498c))

## 0.1.0

- Add the initial Hebog repository scaffold and source-finder development plan.
