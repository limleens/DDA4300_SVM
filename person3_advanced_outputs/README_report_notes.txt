Suggested report interpretation:

1. XOR and Double Spiral are synthetic but intentionally difficult nonlinear datasets.
   They are generated, not imported. Their purpose is to stress-test kernel SVMs.

2. The 3D plots do not mean the original data are 3D. The original data are 2D.
   The third axis is z = f(x1, x2), the SVM decision score.

3. The contour plots show f(x)=0 as the decision boundary and f(x)=+-1 as margin contours.

4. Breast Cancer Wisconsin is the real-world validation dataset.
   It prevents the project from relying only on toy examples.

5. Use all_advanced_results_raw.csv as raw output only.
   For the report, use:
      - report_table_accuracy_pivot.csv
      - report_table_best_model_per_dataset.csv
      - report_table_top3_models_per_dataset.csv
      - report_table_compact_best_models.csv

6. Recommended main figures:
      - dataset_xor.png
      - dataset_double_spiral.png
      - boundary_contour_xor_rbf.png
      - boundary_contour_double_spiral_rbf.png
      - 3d_surface_double_spiral_rbf.png
      - rbf_heatmap_double_spiral.png
      - breast_cancer_best_confusion_matrix.png