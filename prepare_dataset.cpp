#include <bits/stdc++.h>
using namespace std;

struct Record {
    vector<double> features;
    int label;
};

int main() {
    ifstream file("Dataset/data_banknote_authentication.txt");
    if (!file.is_open()) {
        cout << "Cannot open dataset!\n";
        return 0;
    }

    vector<Record> data;
    string line;

    while (getline(file, line)) {
        stringstream ss(line);
        string value;
        Record r;

        for (int i = 0; i < 4; i++) {
            getline(ss, value, ',');
            r.features.push_back(stod(value));
        }

        getline(ss, value, ',');
        r.label = stoi(value);

        data.push_back(r);
    }

    file.close();

    vector<Record> class0, class1;

    for (auto r : data) {
        if (r.label == 0)
            class0.push_back(r);
        else
            class1.push_back(r);
    }

    mt19937 rng(42);

    shuffle(class0.begin(), class0.end(), rng);
    shuffle(class1.begin(), class1.end(), rng);

    vector<Record> train, test;

    int train0 = class0.size() * 0.8;
    int train1 = class1.size() * 0.8;

    for (int i = 0; i < class0.size(); i++) {
        if (i < train0)
            train.push_back(class0[i]);
        else
            test.push_back(class0[i]);
    }

    for (int i = 0; i < class1.size(); i++) {
        if (i < train1)
            train.push_back(class1[i]);
        else
            test.push_back(class1[i]);
    }

    shuffle(train.begin(), train.end(), rng);
    shuffle(test.begin(), test.end(), rng);

    vector<double> mn(4, 1e9);
    vector<double> mx(4, -1e9);

    for (auto r : train) {
        for (int j = 0; j < 4; j++) {
            mn[j] = min(mn[j], r.features[j]);
            mx[j] = max(mx[j], r.features[j]);
        }
    }

    // Save normalization parameters for future predictions
    ofstream scaler("Generated_Data_And_Models/feature_scaler.txt");
    for (int j = 0; j < 4; j++) {
        scaler << mn[j] << " " << mx[j] << "\n";
    }

    scaler.close();
    cout << "Feature scaler saved successfully!\n";

    auto normalize = [&](vector<double> x) {
        for (int j = 0; j < 4; j++) {
            if (mx[j] != mn[j])
                x[j] = (x[j] - mn[j]) / (mx[j] - mn[j]);
            else
                x[j] = 0;
        }
        return x;
    };

    ofstream trainIn("Generated_Data_And_Models/train_inputs.txt");
    ofstream trainOut("Generated_Data_And_Models/train_targets.txt");
    ofstream testIn("Generated_Data_And_Models/test_inputs.txt");
    ofstream testOut("Generated_Data_And_Models/test_targets.txt");

    for (auto r : train) {
        vector<double> x = normalize(r.features);

        for (int j = 0; j < 4; j++) {
            if (j) trainIn << ",";
            trainIn << x[j];
        }

        trainIn << "\n";
        trainOut << r.label << "\n";
    }

    for (auto r : test) {
        vector<double> x = normalize(r.features);

        for (int j = 0; j < 4; j++) {
            if (j) testIn << ",";
            testIn << x[j];
        }

        testIn << "\n";
        testOut << r.label << "\n";
    }

    cout << "Dataset preparation completed!\n";
    cout << "Training records: " << train.size() << "\n";
    cout << "Testing records: " << test.size() << "\n";
    cout << "Training Class 0: " << train0 << "\n";
    cout << "Training Class 1: " << train1 << "\n";
    cout << "Testing Class 0: " << class0.size() - train0 << "\n";
    cout << "Testing Class 1: " << class1.size() - train1 << "\n";

    return 0;
}