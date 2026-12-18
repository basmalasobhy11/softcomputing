#include "NeuralNetwork.h"

// Read input features from a file
vector<vector<double>> readInputs(string filename) {

    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot open file: " << filename << endl;
        exit(1);
    }
    vector<vector<double>> data;
    string line;

    while (getline(file, line)) {
        stringstream ss(line);
        string value;
        vector<double> row;

        while (getline(ss, value, ',')) {
            row.push_back(stod(value));
        }

        if (!row.empty())
            data.push_back(row);
    }

    return data;
}

// Read binary targets
vector<vector<double>> readTargets(string filename) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot open file: " << filename << endl;
        exit(1);
    }
    vector<vector<double>> targets;
    double value;

    while (file >> value) {
        targets.push_back({value});
    }
    file.close();
    return targets;
}


void evaluateDetailed(
    NeuralNetwork& model,
    vector<vector<double>> inputs,
    vector<vector<double>> targets
) {
    int TP = 0, TN = 0, FP = 0, FN = 0;
    if (inputs.size() != targets.size()) {
        cout << "Error: Inputs and targets sizes do not match!\n";
        return;
    }

    if (inputs.empty()) {
        cout << "Error: Training data is empty!\n";
        return;
    }
    for (int i = 0; i < inputs.size(); i++) {
        vector<double> output = model.predict(inputs[i]);

        int predicted = (output[0] >= 0.5) ? 1 : 0;
        int actual = (targets[i][0] >= 0.5) ? 1 : 0;

        if (predicted == 1 && actual == 1)
            TP++;
        else if (predicted == 0 && actual == 0)
            TN++;
        else if (predicted == 1 && actual == 0)
            FP++;
        else
            FN++;
    }

    double accuracy = 100.0 * (TP + TN) / inputs.size();

    double precision = (TP + FP == 0) ?
        0 : (double)TP / (TP + FP);

    double recall = (TP + FN == 0) ?
        0 : (double)TP / (TP + FN);

    double f1 = (precision + recall == 0) ?
        0 : 2 * precision * recall / (precision + recall);

    cout << fixed << setprecision(4);

    cout << "\nConfusion Matrix:\n";
    cout << "                 Predicted 0   Predicted 1\n";
    cout << "Actual 0             " << TN << "             " << FP << "\n";
    cout << "Actual 1             " << FN << "             " << TP << "\n";

    cout << "\nAccuracy: " << accuracy << "%\n";
    cout << "Precision: " << precision * 100 << "%\n";
    cout << "Recall: " << recall * 100 << "%\n";
    cout << "F1-score: " << f1 * 100 << "%\n";
}

int main() {
    srand(42);

    // Read original normalized data
    vector<vector<double>> trainInputs =
        readInputs("Generated_Data_And_Models/train_inputs.txt");

    vector<vector<double>> testInputs =
        readInputs("Generated_Data_And_Models/test_inputs.txt");

    // Read fuzzy-transformed data
    vector<vector<double>> fuzzyTrainInputs =
        readInputs("Generated_Data_And_Models/fuzzy_train_inputs.txt");

    vector<vector<double>> fuzzyTestInputs =
        readInputs("Generated_Data_And_Models/fuzzy_test_inputs.txt");

    // Read targets
    vector<vector<double>> trainTargets =
        readTargets("Generated_Data_And_Models/train_targets.txt");

    vector<vector<double>> testTargets =
        readTargets("Generated_Data_And_Models/test_targets.txt");

    cout << "Data loaded successfully!\n";

    cout << "Training samples: " << trainInputs.size() << endl;
    cout << "Testing samples: " << testInputs.size() << endl;

    // Model A: Standalone Neural Network
    cout << "\n===== STANDALONE NEURAL NETWORK =====\n";

    NeuralNetwork normalNN(4, {8}, 1, 0.1, 5000);

    normalNN.train(trainInputs, trainTargets);

    cout << "\nTesting Standalone NN:\n";
    evaluateDetailed(normalNN, testInputs, testTargets);

    normalNN.save("Generated_Data_And_Models/normal_model.txt");

    // Model B: Hybrid Neuro-Fuzzy
    cout << "\n===== HYBRID NEURO-FUZZY =====\n";

    NeuralNetwork hybridNN(12, {8}, 1, 0.1, 5000);

    hybridNN.train(fuzzyTrainInputs, trainTargets);

    cout << "\nTesting Hybrid Model:\n";
    evaluateDetailed(hybridNN, fuzzyTestInputs, testTargets);

    hybridNN.save("Generated_Data_And_Models/hybrid_model.txt");

    return 0;
}