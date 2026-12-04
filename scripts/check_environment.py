import sys
import numpy
import pandas
import xarray

def main():
    print("Python:", sys.version)
    print("NumPy:", numpy.__version__)
    print("Pandas:", pandas.__version__)
    print("Xarray:", xarray.__version__)
    print("Environment check completed successfully.")

if __name__ == "__main__":
    main()
