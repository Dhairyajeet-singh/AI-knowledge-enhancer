import numpy as np 
import pandas as pd

class perceptron:
    """
    perceptron classifier
    alpha: float (learning rate)

    n_inter: int    passes over the training dataset

    random_state: int (will be used for random seed generation)

    --------------------------------------------------------------------------------------

    Attributes

    w_: 1d-array   (weights after fitting)

    b_: scaler     (Bias after fitting)

    errors_: list   (Number of Misclassifications in each epoch)


    """
    def __init__(self, alpha = 0.01, n_iter= 50, random_state=1):
        self.alpha = alpha 
        self.n_iter = n_iter
        self.random_state = random_state
    def fit(self, X , y):
        """
        Fit training data

        Parameters
        ----------------------------------------------------------

        X: Main features, (excluding target feature)

        y: Target feature  (s)

        -----------------------------------------------------------

        Returns

        self: object
        """

        rgen = np.random.RandomState(self.random_state) #random seed gen
        self.w_ = rgen.normal(loc=0.0, scale=0.01, size = X.shape[1]) #assign a random small value to w

        self.b_ = np.float(0.) #assigned 0 as initial bias

        self.errors=[] #empty error list, it will include wrongly predicted target vals

        for _ in range(self.n_iter):
            errors = 0
            for xi,target in zip(X,y):
                update = self.alpha * (target - self.predict(xi))
                self.w_ += update *xi
                self.b_ += update
                errors+= int(update != 0.0)
            self.errors_.append(errors)
        return self
    def net_input(self, X):
        return np.dot(X, self.w_) + self.b_
    
    def predict(self, X):
        return np.where(self.net_input(X)>= 0.0, 1,0) 