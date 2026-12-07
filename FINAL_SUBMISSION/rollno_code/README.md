# WiDS ADHD and recorded sex prediction
Use Python 3.13.9 and run python -m pip install -r requirements.txt.
Place the extracted competition files in rollno_code/data or set DATA_DIR to the WiDS directory or ZIP.
From rollno_code, run `jupyter execute run_all.ipynb` or open the notebook and select Run All. The joint split and CV use seed 42.
The packaged Table 2 is archived. Set WIDS_EVALUATE_HOLDOUT=1 only for an authorised frozen-model replay.
