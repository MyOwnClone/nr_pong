echo "Creating train and infer venv"
python -m venv .train-infer-venv
source .train-infer-venv/bin/activate
pip install -r train-infer-requirements.txt
python viewer/viewer.py --test

if [ $? -eq 0 ]; then
    echo "Train and infer dependency instalation succeded, test passed"
else
    echo "Train and infer instalation failed, check error messages!"
fi