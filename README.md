### Mini Research Problem (MRP) 
### Small but Competitive: A Lightweight Vision-Language Model for Radiology Report Generation
### Author: Bo Zhou 

### Objective 
This project tests whether a small model built from pretrained parts can match a specialized model for radiology report generation. I use a frozen chest x-ray encoder (Rad-DINO) and a small pretrained language model (DistilGPT2), train new projection and cross-attention layers, fine-tune the language model, and compare against R2Gen's reported results on IU X-Ray under the same evaluation protocol. 

### Files 
- MRP_code.ipynb: code (directly run in google colab with a T4 GPU).   
- results: all relevant outputs, including case review figures (failure, normal, partial success), performance comparison table, and a bar chart for performance.     
- MRP_presentation_bozhou.pdf: slides for final presentation.  
- mrp_workflow.png: training and evaluation workflow along with all associated model components.      

### Notebook Structure (MRP_code.ipynb)
- setup: check GPU, install required packages, install Java for METEOR  
- data: download and cache input images (IU X-ray) and load annotation.json 
- configuration: set up model names, hyperparameters, decoding settings
- report cleaning: R2Gen's cleaning function and <unk> vocabulary, applied to reference and generated reports.
- feature extraction: Rad-DINO (frozen) extract features from images, cached to Drive 
- model setup: projection MLP + DistilGPT2 with cross-attention, beam search decoding
- evaluation metrics: function to set up BLEU 1-4, METEOR, ROUGE-L 
- train & evaluate models for seed 42-44: training loop, test evaluation, and comparison table to compare model performance with baseline (R2Gen) 
- generate bar chart: models (seed 42-44 & average) performance comparison with R2Gen 
- case review: abnormal findings check & example cases (normal, partial success, failure) review 

### Results & Conclusion  
- Averaged over 3 seeds, the model matches or exceeds R2Gen on BLEU-1 to 4 and METEOR (BLEU-4 0.171 vs 0.165, METEOR 0.198 vs 0.187) and ties on ROUGE-L (0.370 vs 0.371).
- Reusing pretrained parts like vision encoder and language model reduces hardware cost and training time.
- Model frequently misses abnormal findings, so clinical efficacy metrics (CheXbert-F1) are still needed.  


### How to run 
1. Load MRP_code.ipynb in Google Colab and select runtime -> change runtime type -> T4 GPU.
2. Run cells from top to bottom. (the notebook will need to mount Google Drive and uses MyDrive/iu_xray_project to store dataset, extracted features, trained models, and results)
3. Train models & review bar chart/cases in cells. (if trained models already exist in trained_models/run2/, they are loaded and evaluated; otherwise all three seeds are trained with around 15min for each seed)
