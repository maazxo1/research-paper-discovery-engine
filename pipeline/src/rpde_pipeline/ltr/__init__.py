"""Learning-to-rank (plan step 3.7): training data, LightGBM training and export.

Features are computed by the production TypeScript extractor (`tools/eval-runner` ltr.ts);
Python only maps queries to doc ids, embeds them, trains and exports the model.
"""
