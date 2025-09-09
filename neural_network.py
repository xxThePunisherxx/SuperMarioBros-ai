# import numpy as np
# from typing import List, Callable, NewType, Optional


# ActivationFunction = NewType('ActivationFunction', Callable[[np.ndarray], np.ndarray])

# sigmoid = ActivationFunction(lambda X: 1.0 / (1.0 + np.exp(-X)))
# tanh = ActivationFunction(lambda X: np.tanh(X))
# relu = ActivationFunction(lambda X: np.maximum(0, X))
# leaky_relu = ActivationFunction(lambda X: np.where(X > 0, X, X * 0.01))
# linear = ActivationFunction(lambda X: X)



# class FeedForwardNetwork(object):
#     def __init__(self,
#                  layer_nodes: List[int],
#                  hidden_activation: ActivationFunction,
#                  output_activation: ActivationFunction,
#                  init_method: Optional[str] = 'uniform',
#                  seed: Optional[int] = None):
#         self.params = {}
#         self.layer_nodes = layer_nodes
#         # print(self.layer_nodes)
#         self.hidden_activation = hidden_activation
#         self.output_activation = output_activation
#         self.inputs = None
#         self.out = None

#         self.rand = np.random.RandomState(seed)

#         # Initialize weights and bias
#         for l in range(1, len(self.layer_nodes)):
#             if init_method == 'uniform':
#                 self.params['W' + str(l)] = np.random.uniform(-1, 1, size=(self.layer_nodes[l], self.layer_nodes[l-1]))
#                 self.params['b' + str(l)] = np.random.uniform(-1, 1, size=(self.layer_nodes[l], 1))
            
#             else:
#                 raise Exception('Implement more options, bro')

#             self.params['A' + str(l)] = None
        
        
#     def feed_forward(self, X: np.ndarray) -> np.ndarray:
#         A_prev = X
#         L = len(self.layer_nodes) - 1  # len(self.params) // 2

#         # Feed hidden layers
#         for l in range(1, L):
#             W = self.params['W' + str(l)]
#             b = self.params['b' + str(l)]
#             Z = np.dot(W, A_prev) + b
#             A_prev = self.hidden_activation(Z)
#             self.params['A' + str(l)] = A_prev

#         # Feed output
#         W = self.params['W' + str(L)]
#         b = self.params['b' + str(L)]
#         Z = np.dot(W, A_prev) + b
#         out = self.output_activation(Z)
#         self.params['A' + str(L)] = out

#         self.out = out
#         return out

#     def softmax(self, X: np.ndarray) -> np.ndarray:
#         return np.exp(X) / np.sum(np.exp(X), axis=0)

# def get_activation_by_name(name: str) -> ActivationFunction:
#     activations = [('relu', relu),
#                    ('sigmoid', sigmoid),
#                    ('linear', linear),
#                    ('leaky_relu', leaky_relu),
#                    ('tanh', tanh),
#     ]

#     func = [activation[1] for activation in activations if activation[0].lower() == name.lower()]
#     assert len(func) == 1

#     return func[0]
import numpy as np
from typing import List, Callable, NewType, Optional


# =========================================================================
# 1. Activation Functions
#    These are the non-linear functions used in the neural network.
# =========================================================================
ActivationFunction = NewType('ActivationFunction', Callable[[np.ndarray], np.ndarray])

def sigmoid(X: np.ndarray) -> np.ndarray:
    """The sigmoid activation function."""
    return 1.0 / (1.0 + np.exp(-X))

def tanh(X: np.ndarray) -> np.ndarray:
    """The hyperbolic tangent activation function."""
    return np.tanh(X)

def relu(X: np.ndarray) -> np.ndarray:
    """The Rectified Linear Unit (ReLU) activation function."""
    return np.maximum(0, X)

def leaky_relu(X: np.ndarray) -> np.ndarray:
    """The Leaky ReLU activation function."""
    return np.where(X > 0, X, X * 0.01)

def linear(X: np.ndarray) -> np.ndarray:
    """The linear activation function."""
    return X

def softmax(X: np.ndarray) -> np.ndarray:
    """
    Softmax activation function for output probabilities.
    Includes numerical stability to prevent overflow.
    """
    e_x = np.exp(X - np.max(X))
    return e_x / np.sum(e_x, axis=0, keepdims=True)

def get_activation_by_name(name: str) -> ActivationFunction:
    """Returns an activation function by its name."""
    activations = [('relu', relu),
                   ('sigmoid', sigmoid),
                   ('linear', linear),
                   ('leaky_relu', leaky_relu),
                   ('tanh', tanh),
                   ('softmax', softmax)
    ]

    func = [activation[1] for activation in activations if activation[0].lower() == name.lower()]
    assert len(func) == 1, f"Activation function '{name}' not found."
    return func[0]


# =========================================================================
# 2. FeedForwardNetwork Class
#    This class implements a basic feed-forward neural network.
# =========================================================================
class FeedForwardNetwork(object):
    def __init__(self,
                 layer_nodes: List[int],
                 hidden_activation: ActivationFunction,
                 output_activation: ActivationFunction,
                 init_method: Optional[str] = 'uniform',
                 seed: Optional[int] = None,
                 include_bias: bool = True):
        """
        Initializes the feed-forward neural network.

        Args:
            layer_nodes (List[int]): List specifying the number of nodes in each layer.
            hidden_activation (ActivationFunction): The activation function for hidden layers.
            output_activation (ActivationFunction): The activation function for the output layer.
            init_method (str, optional): The weight initialization method.
                Options: 'uniform', 'he', 'xavier'. Defaults to 'uniform'.
            seed (int, optional): The random seed for reproducibility. Defaults to None.
            include_bias (bool, optional): Whether to include bias terms. Defaults to True.
        """
        self.params = {}
        self.layer_nodes = layer_nodes
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.inputs = None
        self.out = None
        self.include_bias = include_bias

        self.rand = np.random.RandomState(seed)

        # Initialize weights and bias
        for l in range(1, len(self.layer_nodes)):
            n_prev = self.layer_nodes[l-1]
            n_curr = self.layer_nodes[l]

            if init_method == 'uniform':
                self.params[f'W{l}'] = self.rand.uniform(-1, 1, size=(n_curr, n_prev))
            elif init_method == 'he':
                # He initialization for ReLU activation functions
                std_dev = np.sqrt(2.0 / n_prev)
                self.params[f'W{l}'] = self.rand.randn(n_curr, n_prev) * std_dev
            elif init_method == 'xavier':
                # Xavier/Glorot initialization for tanh/sigmoid
                limit = np.sqrt(6.0 / (n_prev + n_curr))
                self.params[f'W{l}'] = self.rand.uniform(-limit, limit, size=(n_curr, n_prev))
            else:
                raise ValueError(f"Unknown initialization method: '{init_method}'")
            
            if self.include_bias:
                if init_method == 'uniform' or init_method == 'xavier':
                    # For these methods, bias is usually initialized uniformly or to zero
                    self.params[f'b{l}'] = self.rand.uniform(-1, 1, size=(n_curr, 1))
                else:
                    # He initialization often uses zero bias
                    self.params[f'b{l}'] = np.zeros((n_curr, 1))
            else:
                self.params[f'b{l}'] = np.zeros((n_curr, 1))

            self.params[f'A{l}'] = None
        
    def feed_forward(self, X: np.ndarray) -> np.ndarray:
        """
        Performs a forward pass through the network.

        Args:
            X (np.ndarray): The input data.

        Returns:
            np.ndarray: The network's output.
        """
        A_prev = X
        num_layers = len(self.layer_nodes) - 1

        # Feed hidden layers
        for l in range(1, num_layers):
            W = self.params[f'W{l}']
            b = self.params[f'b{l}']
            Z = np.dot(W, A_prev) + b
            A_prev = self.hidden_activation(Z)
            self.params[f'A{l}'] = A_prev

        # Feed the final output layer
        W = self.params[f'W{num_layers}']
        b = self.params[f'b{num_layers}']
        Z = np.dot(W, A_prev) + b
        out = self.output_activation(Z)
        self.params[f'A{num_layers}'] = out

        self.out = out
        return out
