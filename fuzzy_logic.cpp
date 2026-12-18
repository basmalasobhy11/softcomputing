#include <bits/stdc++.h>
using namespace std;

// Triangular membership function
double triangularMF(double x, double a, double b, double c) {
    if (x < a || x > c)
        return 0.0;

    if (x == b)
        return 1.0;

    if (x < b) {
        if (b == a) return 1.0;
        return (x - a) / (b - a);
    }

    if (c == b) return 1.0;
    return (c - x) / (c - b);
}

// Convert 4 features into 12 fuzzy values
vector<double> fuzzify(vector<double> features) {
    vector<double> result;

    for (double x : features) {
        double low = triangularMF(x, 0.0, 0.0, 0.5);
        double medium = triangularMF(x, 0.0, 0.5, 1.0);
        double high = triangularMF(x, 0.5, 1.0, 1.0);

        result.push_back(low);
        result.push_back(medium);
        result.push_back(high);
    }

    return result;
}

// Read input file and generate fuzzy output file
void processFile(string inputName, string outputName) {
    ifstream input(inputName);
    ofstream output(outputName);

    if (!input.is_open()) {
        cout << "Cannot open input file: " << inputName << endl;
        return;
    }

    if (!output.is_open()) {
        cout << "Cannot create output file: " << outputName << endl;
        return;
    }

    string line;
    int rows = 0;

    while (getline(input, line)) {
        stringstream ss(line);
        string value;
        vector<double> features;

        while (getline(ss, value, ',')) {
            features.push_back(stod(value));
        }

        if (features.size() != 4) {
            cout << "Invalid row found!\n";
            continue;
        }

        vector<double> fuzzyValues = fuzzify(features);

        for (int i = 0; i < fuzzyValues.size(); i++) {
            if (i > 0)
                output << ",";

            output << fixed << setprecision(6) << fuzzyValues[i];
        }

        output << "\n";
        rows++;
    }

    cout << inputName << " -> " << outputName
         << " | Rows: " << rows << "\n";
}

int main() {
    processFile(
        "Generated_Data_And_Models/train_inputs.txt",
        "Generated_Data_And_Models/fuzzy_train_inputs.txt"
    );

    processFile(
        "Generated_Data_And_Models/test_inputs.txt",
        "Generated_Data_And_Models/fuzzy_test_inputs.txt"
    );
    cout << "\nFuzzy transformation completed!\n";

    return 0;
}
