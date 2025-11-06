import pandas as pd
import argparse

def main():
    def parse_arguments():
        parser = argparse.ArgumentParser(description="Summarize dataset")
        parser.add_argument("-i", "--input", required=True, help="Input image stats TSV file")
        return parser.parse_args()

    args = parse_arguments()

    df = pd.read_csv(args.input, sep='\t')
    
    



if __name__ == "__main__":
    pass