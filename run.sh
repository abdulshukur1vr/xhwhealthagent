#!/usr/bin/env bash

PROJECT_ROOT=$(cd "$(dirname "$0")"; pwd)

cd ${PROJECT_ROOT}

export PYTHONPATH="${PROJECT_ROOT}/src"

set -e

PROJECT_NAME="xhwhealthagent"
VENV_DIR=".venv"
PYTHON_BIN="python3"


echo "=================================="
echo " Starting ${PROJECT_NAME}"
echo "=================================="


#
# Check Python
#
if ! command -v ${PYTHON_BIN} &> /dev/null
then
    echo "ERROR: python3 not found"
    exit 1
fi


#
# Create virtual environment if missing
#
if [ ! -d "${VENV_DIR}" ]; then

    echo "Creating Python virtual environment..."

    ${PYTHON_BIN} -m venv ${VENV_DIR}

    echo "Virtual environment created."

else

    echo "Using existing virtual environment."

fi


#
# Activate environment
#
source ${VENV_DIR}/bin/activate


echo "Python:"
python --version


#
# Upgrade pip
#
python -m pip install --upgrade pip setuptools wheel


#
# Install dependencies
#
if [ -f requirements.txt ]; then

    echo "Installing dependencies..."

    pip install -r requirements.txt

else

    echo "WARNING: requirements.txt missing"

fi


#
# Start agent
#
echo "Launching hardware health agent..."

python src/main.py
