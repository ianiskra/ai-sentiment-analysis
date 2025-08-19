#!/usr/bin/python

import random
from typing import Callable, Dict, List, Tuple, TypeVar, DefaultDict
from util import *

FeatureVector = Dict[str, int]
WeightVector = Dict[str, float]
Example = Tuple[FeatureVector, int]

############################################################
# Problem 1: binary classification
############################################################

############################################################
# Problem 1a: feature extraction


def extractWordFeatures(x: str) -> FeatureVector:
    """
    Extract word features for a string x. Words are delimited by
    whitespace characters only.
    @param string x:
    @return dict: feature vector representation of x.
    Example: "I am what I am" --> {'I': 2, 'am': 2, 'what': 1}
    """
    pass
    # ### START CODE HERE ###
    
    # Create dictionary
    feature = {}
    
    # Words delimited by whitespace
    words = x.split()

    for word in words:
        ## Check condition inside dictionary
        if word in feature:
            feature[word] += 1

        # Create item
        else:
            feature[word] = 1

    return feature
    # ### END CODE HERE ###


############################################################
# Problem 1b: stochastic gradient descent

T = TypeVar("T")


def learnPredictor(
    trainExamples: List[Tuple[T, int]],
    validationExamples: List[Tuple[T, int]],
    featureExtractor: Callable[[T], FeatureVector],
    numEpochs: int,
    eta: float,
) -> WeightVector:
    """
    Given |trainExamples| and |validationExamples| (each one is a list of (x,y)
    pairs), a |featureExtractor| to apply to x, and the number of epochs to
    train |numEpochs|, the step size |eta|, return the weight vector (sparse
    feature vector) learned.

    You should implement stochastic gradient descent.

    Notes:
    - Only use the trainExamples for training!
    - You should call evaluatePredictor() on both trainExamples and validationExamples
    to see how you're doing as you learn after each epoch.
    - The predictor should output +1 if the score is precisely 0.
    """
    weights = {}  # feature => weight
    # ### START CODE HERE ###

    # Stochastic Gradient Descent
    # Loop through Epochs and Trainexps
    for t in range(numEpochs):
        for x, y in trainExamples:
            # Prof: Perform Update on Individual Losses
            # Go through training set perform an update

            # Get Features
            features = featureExtractor(x)
            score = dotProduct(features, weights)
            
            # Refer to Step Size Lecture
            # Prof: What eta should be
            # Step Size >= 0, if small, then small steps, stable alg
            # Larger eta = more aggressive steps
            
            # Check what the margin is

            # Train Data -> Design Learning Alg -> Output Predictor in Classifcation (Classifier)
            # Classifier new inputs -> Produce Output Label
            # Classifier is rep by Decision Boundary
            # Best Classifier = Calcs lowest loss = Optimization Alg

            if y * score < 1:
                increment(weights, eta*y, features)

        # Predictor
        # Use DOT product
        # if 1 > 0
        # else 0 < -1
        predictor = lambda x: (1 if dotProduct(features, weights) >= 0
                               else -1)
        # See our error and Test Set error
        testError = evaluatePredictor(validationExamples, predictor)
        # Training Error
        trainError = evaluatePredictor(trainExamples, predictor)
        # print(f'epoch {t}: Test Error = {testError}, Training Error = {trainError}')


    # ### END CODE HERE ###
    return weights


############################################################
# Problem 1c: generate test case


def generateDataset(numExamples: int, weights: WeightVector) -> List[Example]:
    """
    Return a set of examples (phi(x), y) randomly which are classified correctly by
    |weights|.
    """
    random.seed(42)

    # Return a single example (phi(x), y).
    # phi(x) should be a dict whose keys are a subset of the keys in weights
    # and values can be anything (randomize!) with a score for the given weight vector.
    # y should be 1 or -1 as classified by the weight vector.
    # y should be 1 if the score is precisely 0.

    # Note that the weight vector can be arbitrary during testing.
    def generateExample() -> Tuple[Dict[str, int], int]:
        phi = None
        y = None
        # ### START CODE HERE ###
        # Generate single exp of 
        # construct phi s.t. it has the same number keys as in weights
        # How many keys do we need to select for our subset.
        # It wants a random subset
        # "Select randomly weight.keys from WeightVector and assign a value to each of these selected keys.

        # Create dict for phi
        phi = {}
        # If 50 selected in weights, we get the keys randomly
        keys_to_get = random.randint(1, len(weights.keys()))

        # Grab all keys
        keys = list(weights.keys())

        for i in range(keys_to_get):
            key = random.choice(keys)
            # add to phi
            phi[key] = random.random()

        score = dotProduct(phi,weights)
        if score >= 0:
            y = 1
        else:
            y = -1
        

        # ### END CODE HERE ###
        return (phi, y)

    return [generateExample() for _ in range(numExamples)]


############################################################
# Problem 1d: character features


def extractCharacterFeatures(n: int) -> Callable[[str], FeatureVector]:
    """
    Return a function that takes a string |x| and returns a sparse feature
    vector consisting of all n-grams of |x| without spaces mapped to their n-gram counts.
    EXAMPLE: (n = 3) "I like tacos" --> {'Ili': 1, 'lik': 1, 'ike': 1, ...
    You may assume that n >= 1.
    """

    def extract(x):
        pass
        # ### START CODE HERE ###
        # which maps each string of n characters to the number of times it occurs, ignoring whitespace and tabs

        # iliketacos
        # Find the all potential n-grams
        ngrams = {}

        x = x.replace(" ", "")
        x = x.replace("\t","")

        for i in range(len(x) - (n-1)):
            # Grab substring of x
            ngram = x[i:i+n]

            # Check dictionary
            if ngram in ngrams:
                ngrams[ngram] += 1
            else:
                ngrams[ngram] = 1

        return ngrams

        # ### END CODE HERE ###

    return extract


############################################################
# Problem 1e:
#
# Helper function to test 1e.
#
# To run this function, run the command from termial with `n` replaced
#
# $ python -c "from submission import *; testValuesOfN(n)"
#


def testValuesOfN(n: int):
    """
    Use this code to test different values of n for extractCharacterFeatures
    This code is exclusively for testing.
    Your full written solution for this problem must be submitted.
    """
    trainExamples = readExamples("polarity.train")
    validationExamples = readExamples("polarity.dev")
    featureExtractor = extractCharacterFeatures(n)
    weights = learnPredictor(
        trainExamples, validationExamples, featureExtractor, numEpochs=20, eta=0.01
    )
    outputWeights(weights, "weights")
    outputErrorAnalysis(
        validationExamples, featureExtractor, weights, "error-analysis"
    )  # Use this to debug
    trainError = evaluatePredictor(
        trainExamples,
        lambda x: (1 if dotProduct(featureExtractor(x), weights) >= 0 else -1),
    )
    validationError = evaluatePredictor(
        validationExamples,
        lambda x: (1 if dotProduct(featureExtractor(x), weights) >= 0 else -1),
    )
    print(
        (
            "Official: train error = %s, validation error = %s"
            % (trainError, validationError)
        )
    )


############################################################
# Problem 2b: K-means
############################################################


def kmeans(
    examples: List[Dict[str, float]], K: int, maxEpochs: int
) -> Tuple[List, List, float]:
    """
    examples: list of examples, each example is a string-to-float dict representing a sparse vector.
    K: number of desired clusters. Assume that 0 < K <= |examples|.
    maxEpochs: maximum number of epochs to run (you should terminate early if the algorithm converges).
    Return: (length K list of cluster centroids,
            list of assignments (i.e. if examples[i] belongs to centers[j], then assignments[i] = j),
            final reconstruction loss)
    """
    # ### START CODE HERE ###
    # You should initialize your k cluster centers to random elements of examples
    # Random pick k random cluster centers
    cluster_centers = random.sample(examples, K)

    # Compute Dot Product for All Examples
    example_norms = []
    for ex in examples:
        example_norms.append(dotProduct(ex, ex))
    
    # Empty Assignments for cluster index each ex belongs to
    assignments = []

    # Iterate a max # of Epochs
    for epoch in range(maxEpochs):

        # Compute DOT Product of current centers
        center_norms = []
        for c in cluster_centers:
            center_norms.append(dotProduct(c, c))

        # Create Clusters
        clusters = []
        for _ in range(K):
            clusters.append([])

        # New Assignments for this epoch
        new_assignments = []

        # Assign the example to the closest center
        for example_index in range(len(examples)):

            # Get distances to each cluster 
            distances = []

            # Check each cluster center and calculate distance to it
            for cluster_index in range(K):
                distance = (
                    example_norms[example_index]
                    - 2 * dotProduct(examples[example_index], cluster_centers[cluster_index])
                    + center_norms[cluster_index]
                )
                distances.append(distance)

            # Calculate shortest distance
            shortest_distance = min(distances)

            # Find cluster number for that distance
            cluster_index = distances.index(shortest_distance)

            # Add it to assignments and clusters
            new_assignments.append(cluster_index)
            clusters[cluster_index].append(examples[example_index])

        # If new assignments are the same as previous iteration, Convergence
        if new_assignments == assignments:
            break
        assignments = new_assignments

        # Recalculate cluster centers
        changed = False
        for cluster_index in range(K):

            # Compute the average feature vector for this cluster
            avg = {}
            count = len(clusters[cluster_index])

            # Add all feature vectors in the cluster
            # GO through each example
            for example in clusters[cluster_index]:
                for feature, value in example.items():
                    if feature not in avg:
                        avg[feature] = 0.0
                    avg[feature] += value

            # Divide by the number of examples in the cluster
            for feature in avg:
                avg[feature] /= count

            # Check if the cluster center has changed
            if cluster_centers[cluster_index] != avg:
                changed = True
            cluster_centers[cluster_index] = avg

        # If no cluster centers changed then we have converged!
        if not changed:
            break

    # Compute the DOT Product of current centers
    center_norms = []
    for c in cluster_centers:
        center_norms.append(dotProduct(c, c))

    # Reconstruction Loss
    loss = 0
    for cluster_index in range(len(examples)):
        distance = (
            example_norms[cluster_index]
            - 2 * dotProduct(examples[cluster_index], cluster_centers[assignments[cluster_index]])
            + center_norms[assignments[cluster_index]]
        )
        loss += distance

    # Return centers[j], then assignments[i] = j), final reconstruction loss
    return cluster_centers, assignments, loss

    # ### END CODE HERE ###


    
# for i in range(3, 10):

#     fe = extractCharacterFeatures(i)

#     sentence = "hello world"
#     result = fe(sentence)
#     print(result)
#     trainExamples = readExamples("polarity.train")
#     devExamples = readExamples("polarity.dev")

#     weights = learnPredictor(trainExamples, devExamples, fe, 5, 0.01)
#     # print(weights)

#     ## Evaluate Performance
#     outputWeights(weights, "weights")
#     outputErrorAnalysis(
#         devExamples, fe, weights, "error-analysis"
#     )  # Use this to debug
#     trainError = evaluatePredictor(
#         trainExamples,
#         lambda x: (1 if dotProduct(fe(x), weights) >= 0 else -1),
#     )
#     devError = evaluatePredictor(
#         devExamples,
#         lambda x: (1 if dotProduct(fe(x), weights) >= 0 else -1),
#     )
#     print(("Ngram Size = %f, Official: train error = %s, dev error = %s" % (i, trainError, devError)))

# extractCharacterFeatures(5)
# extractCharacterFeatures(2)
# extractCharacterFeatures(4)