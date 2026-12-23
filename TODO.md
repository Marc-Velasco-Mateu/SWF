# TODO

This is the markdown todo file for the WaterMINT Surface Water Fraction project.

## Download

Tasks related to the ackquisition of new data.

- [ ] Prepare the aggregation of MCDWD_L3 files
    - [ ] Download and aggregate the rest of MCDWD_L3 files
- [ ] Download and aggregate the rest of DLR Global WaterPack files
- [ ] Prepare the acquisition of Global Surface Water Dataset
    - [ ] Create download scripts
    - [ ] Upload jobs
    - [ ] Validate and explain in notebook 1

## Harmonisation

- [ ] Revise harmonisation. LPDR features now seem to lower model performance. Could the temporal synchronisation have been done wrongly? Revise which directions were used originally and why (temporal closeness)

## Analysis

## Training

- [ ] Understand why there is a loss of precision when more features are added
- [ ] Remove training data fractioning
- [ ] Conduct a more thorough feature study

# DONE

- [x] Add ESA CCI Land Cover to the Landcovers list
- [x] Remove statistics from the notebooks 2 analysis (mean, min, max...) on LPDR and LPDR QA
- [x] Remove SWF computed by observable pixels and not generally (strong bias)
- [x] Color the sea so it clearly shows that it is water and not dry land
- [x] Prepare the aggregation of DLR Global WaterPack files
- [x] Expand preprocessing
- [x] Expand model selection