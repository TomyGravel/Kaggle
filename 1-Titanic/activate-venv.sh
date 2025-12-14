#bash script

python3 -m venv venv
source venv/bin/activate
echo "Virtual environment activated."


pip install pandas numpy matplotlib
echo "Required packages installed: pandas, numpy, matplotlib."
freeze > requirements.txt
echo "Package list saved to requirements.txt."
echo "Setup complete. You can now use the virtual environment."

