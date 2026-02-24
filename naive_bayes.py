import numpy as np

class NaiveBayesClassifier:
    
    def __init__(self):
        self.classes = None
        self.class_priors = {}
        self.means = {}
        self.stds = {}
    
    def fit(self, X, y):
        self.classes = np.unique(y)
        n_samples = len(y)
        
        print(f"Training Naive Bayes Classifier")
        print(f"Number of classes: {len(self.classes)}")
        print(f"Classes: {self.classes}")
        
        # Calculate prior probability for each class
        for c in self.classes:
            class_samples = np.sum(y == c)
            self.class_priors[c] = class_samples / n_samples
            
            print(f"\nClass '{c}':")
            print(f"  Samples: {class_samples}")
            print(f"  Prior P({c}) = {self.class_priors[c]:.4f}")
        
        # Calculate mean and std for each feature in each class
        for c in self.classes:
            # Get all samples of this class
            X_class = X[y == c]
            
            # Calculate statistics
            self.means[c] = np.mean(X_class, axis=0)
            self.stds[c] = np.std(X_class, axis=0)
            self.stds[c] = self.stds[c] + 1e-6  # Prevent division by zero
            
            print(f"\nClass '{c}' feature statistics:")
            print(f"  Means: {self.means[c]}")
            print(f"  Stds: {self.stds[c]}")
        
        return self
    
    def gaussian_probability(self, x, mean, std):
        exponent = np.exp(-((x - mean) ** 2) / (2 * std ** 2))
        coefficient = 1 / (np.sqrt(2 * np.pi) * std)
        return coefficient * exponent
    
    def predict_single(self, x):
        posteriors = {}
        
        for c in self.classes:
            # Start with prior probability (using log)
            posterior = np.log(self.class_priors[c])
            
            # Add likelihood for each feature
            for i in range(len(x)):
                likelihood = self.gaussian_probability(x[i], self.means[c][i], self.stds[c][i])
                posterior += np.log(likelihood + 1e-10)  # Small value prevents log(0)
            
            posteriors[c] = posterior
        
        # Return class with highest probability
        return max(posteriors, key=posteriors.get)
    
    def predict(self, X):
        predictions = []
        for x in X:
            predictions.append(self.predict_single(x))
        return np.array(predictions)
    
    def score(self, X, y):
        predictions = self.predict(X)
        accuracy = np.sum(predictions == y) / len(y)
        return accuracy