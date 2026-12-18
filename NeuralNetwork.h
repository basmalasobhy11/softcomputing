#ifndef NEURALNETWORK_H
#define NEURALNETWORK_H

#include <bits/stdc++.h>
using namespace std;

class NeuralNetwork {

private:
    // Architecture
    int inputSize;
    vector<int> hiddenLayers;
    int outputSize;

    // Hyperparameters
    double learningRate;
    int epochs;

    // Weights and Biases
    vector<vector<vector<double>>> weights;
    vector<vector<double>> biases;

    
    // Output of every layer (saved by forward, used by backward)
    // layers[0] = input, layers[last] = output
    vector<vector<double>> layers;
    double sigmoid(double x) {
        return 1.0 / (1.0 + exp(-x));
    }

    double randomWeight() {
        return 2.0 * rand() / RAND_MAX - 1.0;   
    }


 // Calculate MSE
    double calculateError(vector<double> target) {
        double error = 0;
        for (int k = 0; k < outputSize; k++) {
            error += pow(target[k] - layers.back()[k], 2);
        }

        return 0.5 * error;
    }

    //delta_B=Output_B(1-Output_B)(Target_B-Output_B)
    void calculateOutputErrors(vector<vector<double>>& delta, vector<double> target) {
        int L = weights.size();
        for (int j = 0; j < outputSize; j++) {
            double output = layers[L][j];
            delta[L - 1].push_back(output * (1 - output) * (target[j] - output));
        }
    }

 //delta_A=Output_A(1-Output_A)(delta_B * W_AB + delta_C *W_AC)
    void calculateHiddenErrors(vector<vector<double>>& delta) {
        int L = weights.size();
        for (int l = L - 2; l >= 0; l--) {
            for (size_t i = 0; i < layers[l + 1].size(); i++) {
                double sum = 0;
                for (size_t j = 0; j < weights[l + 1].size(); j++) {
                    sum += weights[l + 1][j][i] * delta[l + 1][j];
                }
                double output = layers[l + 1][i];
                delta[l].push_back(output * (1 - output) * sum);
            }
        }
    }

 // W_AB{new} = W_AB{old} + delta_B * Output_A)
    void updateWeights(vector<vector<double>>& delta) {
        for (size_t l = 0; l < weights.size(); l++) {
            for (size_t j = 0; j < weights[l].size(); j++) {
                for (size_t i = 0; i < weights[l][j].size(); i++) {
                    weights[l][j][i] +=learningRate * delta[l][j] * layers[l][i];
                }
                biases[l][j] += learningRate * delta[l][j];
            }
        }
    }

public:
    NeuralNetwork(int in, vector<int> hidden, int out, double lr, int ep) {
        inputSize = in;
        hiddenLayers = hidden;
        outputSize = out;
        learningRate = lr;
        epochs = ep;
        initialize();
    }
    void initialize() {
        vector<int> sizes;
        sizes.push_back(inputSize);
        for (int h : hiddenLayers) sizes.push_back(h);
        sizes.push_back(outputSize);
        for (size_t l = 0; l + 1 < sizes.size(); l++) {
            weights.push_back(vector<vector<double>>(sizes[l + 1], vector<double>(sizes[l])));
            biases.push_back(vector<double>(sizes[l + 1], 0.0));

            for (int j = 0; j < sizes[l + 1]; j++)
                for (int i = 0; i < sizes[l]; i++)
                    weights[l][j][i] = randomWeight();
        }
    }

    vector<double> forward(vector<double> input) {
        layers.clear();
        layers.push_back(input);

        for (size_t l = 0; l < weights.size(); l++) {
            vector<double> next;
            for (size_t j = 0; j < weights[l].size(); j++) {
                double sum = biases[l][j];
                for (size_t i = 0; i < layers[l].size(); i++)
                    sum += weights[l][j][i] * layers[l][i];
                next.push_back(sigmoid(sum));
            }
            layers.push_back(next);
        }
        return layers.back();
    }

    void backward(vector<double> target) {
        vector<vector<double>> delta(weights.size());
        // Step 3: Calculate Output Layer Errors
        calculateOutputErrors(delta, target);
        // Step 5: Calculate Hidden Layer Errors
        calculateHiddenErrors(delta);
        // Step 4 & 6: Update Weights and Biases
        updateWeights(delta);
    }

    void train(vector<vector<double>> inputs, vector<vector<double>> targets) {
        if (inputs.size() != targets.size()) {
            cout << "Error: Inputs and targets sizes do not match!\n";
            return;
        }

        if (inputs.empty()) {
            cout << "Error: Training data is empty!\n";
            return;
        }
        for (int e = 1; e <= epochs; e++) {
            double loss = 0;
            for (size_t i = 0; i < inputs.size(); i++) {
                forward(inputs[i]);
                loss += calculateError(targets[i]);   // error before the update
                backward(targets[i]);
            }
            if (e == 1 || e % 1000 == 0) {
                cout << fixed << setprecision(8);
                cout << "Epoch " << e << "  Loss: " << loss / inputs.size() << endl;
            }
        }
    }

    // Average error + accuracy (output > 0.5 counts as 1) on a data set
   void evaluate(vector<vector<double>> inputs, vector<vector<double>> targets) {
        double loss = 0;
        int correct = 0;
        for (int i = 0; i < inputs.size(); i++) {
            vector<double> out = forward(inputs[i]);
            loss += calculateError(targets[i]);
            bool ok = true;
            for (int k = 0; k < outputSize; k++) {
                int predicted = (out[k] >= 0.5);
                int actual = (targets[i][k] >= 0.5);
                if (predicted != actual) {
                    ok = false;
                    break;
                }
            }
            if (ok)
                correct++;
        }

        cout << "Average Error: " << loss / inputs.size() << endl;
        cout << "Accuracy: " << 100.0 * correct / inputs.size() << "%" << endl;
}

    vector<double> predict(vector<double> input) {
        return forward(input);
    }

    // Save architecture, weights and biases to a text file
    void save(string filename) {
        ofstream file(filename);
        if (!file) {
            cout << "Cannot open " << filename << " for writing" << endl;
            return;
        }
        file << setprecision(17);

        file << inputSize << " " << hiddenLayers.size();
        for (int h : hiddenLayers) file << " " << h;
        file << " " << outputSize << endl;

        for (size_t l = 0; l < weights.size(); l++) {
            for (size_t j = 0; j < weights[l].size(); j++) {
                for (size_t i = 0; i < weights[l][j].size(); i++)
                    file << weights[l][j][i] << " ";
                file << biases[l][j] << endl;
            }
        }
        cout << "Model saved to " << filename << endl;
    }

    // Load a model saved by save() (replaces the current architecture and weights)
    void load(string filename) {
        ifstream file(filename);
        if (!file) {
            cout << "Cannot open " << filename << " for reading" << endl;
            return;
        }

        int numHidden;
        file >> inputSize >> numHidden;
        hiddenLayers.assign(numHidden, 0);
        for (int h = 0; h < numHidden; h++) file >> hiddenLayers[h];
        file >> outputSize;

        // rebuild the weight/bias structure, then fill it from the file
        weights.clear();
        biases.clear();
        initialize();

        for (size_t l = 0; l < weights.size(); l++) {
            for (size_t j = 0; j < weights[l].size(); j++) {
                for (size_t i = 0; i < weights[l][j].size(); i++)
                    file >> weights[l][j][i];
                file >> biases[l][j];
            }
        }
        cout << "Model loaded from " << filename << endl;
    }

};

#endif