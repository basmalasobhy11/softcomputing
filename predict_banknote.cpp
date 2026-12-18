#include <bits/stdc++.h>
#include "NeuralNetwork.h"
using namespace std;

double triangularMF(double x, double a, double b, double c) {
    if (x < a || x > c) return 0.0;
    if (x == b) return 1.0;

    if (x < b) {
        if (b == a) return 1.0;
        return (x - a) / (b - a);
    }

    if (c == b) return 1.0;
    return (c - x) / (c - b);
}

vector<double> fuzzify(vector<double> features) {
    vector<double> fuzzyValues;

    for (double x : features) {
        double low = triangularMF(x, 0, 0, 0.5);
        double medium = triangularMF(x, 0, 0.5, 1);
        double high = triangularMF(x, 0.5, 1, 1);

        fuzzyValues.push_back(low);
        fuzzyValues.push_back(medium);
        fuzzyValues.push_back(high);
    }

    return fuzzyValues;
}

int main() {
    double mn[4], mx[4];

    // Load the training normalization parameters
    ifstream scaler("Generated_Data_And_Models/feature_scaler.txt");

    if (!scaler) {
        cout << "Error: Cannot open feature_scaler.txt\n";
        return 1;
    }

    for (int i = 0; i < 4; i++) {
        scaler >> mn[i] >> mx[i];
    }

    scaler.close();

    // Read the original banknote features
    vector<double> features(4);

    cout << "Enter the 4 banknote features:\n";
    cout << "Variance, Skewness, Curtosis, Entropy\n";

    for (int i = 0; i < 4; i++) {
        cin >> features[i];
    }

    // Normalize using the training min and max
    for (int i = 0; i < 4; i++) {
        features[i] = (features[i] - mn[i]) / (mx[i] - mn[i]);
    }

    // Convert 4 normalized features into 12 fuzzy values
    vector<double> fuzzyValues = fuzzify(features);

    // Load the trained hybrid neural network
    NeuralNetwork hybridNN(12, {8}, 1, 0.1, 5000);
    hybridNN.load("Generated_Data_And_Models/hybrid_model.txt");
    // Make prediction
    vector<double> result = hybridNN.predict(fuzzyValues);

    cout << fixed << setprecision(4);
    cout << "\nModel output: " << result[0] << endl;

    if (result[0] >= 0.5) {
        cout << "Predicted class: 1\n";
        cout << "Result: Forged Banknote (Not Genuine)\n";
    } 
    else {
        cout << "Predicted class: 0\n";
        cout << "Result: Genuine Banknote\n";
    }

    return 0;
}
