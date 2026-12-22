echo "Creating dataset generation venv"
python -m venv .ds-gen-venv
source .ds-gen-venv/bin/activate
pip install -r ds-gen-requirements.txt
python dsgen/dsgen.py --test

if [ $? -eq 0 ]; then
    echo "DS Gen dependency instalation succeded, test passed"
else
    echo "DS Gen dependency instalation failed, check error messages!"
fi