#include<bits/stdc++.h>


using namespace std;

#define N 5
#define KNOWN_M 3
#define KNOWN_C 4


double ComputeGradientSlope(vector<double> X, vector<double> error){
    double sum=0;
    for(int i=0;i<N;i++){
        sum+=X[i]*error[i];
    }
    double gradient = 2*sum/N;
    return gradient;
   
}

double ComputeGradientBias(vector<double> error){
    double sum=0;
    for(int i=0;i<N;i++){
        sum+=error[i];
    }
    double gradient = 2*sum/N;
    return gradient;
}

double ComputeLoss(vector<double> error){
    double sum=0;
    for(int i=0;i<N;i++){
        sum+=(error[i]*error[i]);
    }
    return sum/N;
}

double GetError(double y_pred, double y){
    return y_pred - y;
}

void DisplayData(double loss_history[], double theta[],int epochs){
    cout<<"Final Loss: "<<loss_history[epochs-1]<<endl;
    cout<<"Final Slope and Bias: "<<theta[0]<<" "<<theta[1];
}

double LinearRegression(vector<double> X, vector<double> Y, int epochs, double learning_rate = 0.01){
    ofstream file("loss.txt");
    double loss_history[epochs] = {0};
    double m=0,c=0;
    double grad_m = 0, grad_c=0;
    vector<double> Y_pred(N,0);
    double loss;
    vector<double> error(N,0);
    for(int i=0;i<epochs;i++){
        for(int j=0;j<N;j++){
            Y_pred[j] = m*X[j] + c;
            error[j] = GetError(Y_pred[j], Y[j]);
        }
        grad_m = ComputeGradientSlope(X,error);
        grad_c = ComputeGradientBias(error);
        m -= learning_rate*grad_m;
        c -= learning_rate*grad_c; 
        loss = ComputeLoss(error);
        loss_history[i] = loss;
        file << loss_history[i] <<"\n";
    }
    file.close();

    double theta[2] = {m,c};
    DisplayData(loss_history, theta, epochs);
}

int main(){

    //getting random
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<double> noise(0.0f, 1.0f);
    uniform_real_distribution<double> exes(0.0f, 10.0f);

    // known X and Ys
    vector<double> X(N,0);
    for(int i=0;i<N;i++) X[i] = exes(gen);
    vector<double> Y(N,0);
    for(int i=0;i<N;i++){
        Y[i] = KNOWN_M*X[i] + KNOWN_C + noise(gen);
    }
    int epochs = 1500;
    double learning_rate = 0.01;
    LinearRegression(X,Y,epochs,learning_rate);

    return 0;
}

//learning rate = 0.01
// epochs = 50
// to do
/*
m,c=0,0
in a loop 
predicted_y[i] = m*x[i] + c
error{i} = predicted_y[i] - actual_y[i]

grad_m = m/2 * sum(error)



*/