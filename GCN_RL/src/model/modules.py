"""
networks.py

Core network components used by the graph-based recurrent policy.

This file intentionally preserves the original class structure and parameter
naming as much as possible for checkpoint compatibility.

Contents:
    1. Recurrent modules
        - GRU
        - RNNModel
        - BatchedRNNModel

    2. Graph modules
        - CustomWeightGCN

Notes:
    - This file is organized for readability, but the classes themselves are
      kept structurally close to the original implementation.
    - Avoid renaming classes or internal parameters if pretrained checkpoints
      must still load without conversion.
"""

import jax
import jax.numpy as jnp
import flax
import flax.linen as nn

from flax.linen.initializers import glorot_normal, orthogonal, zeros_init, constant


# ============================================================
# Recurrent modules
# ============================================================

class GRU(nn.Module):
    """
    Single-layer GRU implemented explicitly with scan.

    This custom GRU cell processes a sequence of inputs and maintains a hidden
    state across time. It is used as the building block of `RNNModel`.

    Attributes:
        hidden_dim:
            Hidden-state dimensionality.
    """

    hidden_dim: int

    @nn.compact
    def __call__(self, xs, init_state):
        """
        Args:
            xs:
                Input sequence of shape [seq_len, input_dim].
            init_state:
                Initial hidden state of shape [hidden_dim].

        Returns:
            all_state:
                Hidden states across all time steps, shape
                [seq_len, hidden_dim].
            last_state:
                Final hidden state, shape [hidden_dim].
        """
        seq_len, input_dim = xs.shape

        # Input-to-hidden weights for reset, update, and candidate gates.
        Wi = self.param(
            "Wi",
            glorot_normal(in_axis=1, out_axis=0),
            (self.hidden_dim * 3, input_dim),
        )

        # Hidden-to-hidden weights for reset, update, and candidate gates.
        Wh = self.param(
            "Wh",
            orthogonal(column_axis=0),
            (self.hidden_dim * 3, self.hidden_dim),
        )

        # Bias terms used in the GRU update.
        bi = self.param("bi", zeros_init(), (self.hidden_dim * 3,))
        bn = self.param("bn", zeros_init(), (self.hidden_dim,))

        def _step_fn(h, x):
            """
            One GRU update step.

            Args:
                h:
                    Previous hidden state.
                x:
                    Current input vector.

            Returns:
                next_h:
                    Updated hidden state.
                next_h:
                    Also returned as the output for this time step.
            """
            igates = jnp.split(Wi @ x + bi, 3)
            hgates = jnp.split(Wh @ h, 3)

            reset = nn.sigmoid(igates[0] + hgates[0])
            update = nn.sigmoid(igates[1] + hgates[1])
            new = nn.tanh(igates[2] + reset * (hgates[2] + bn))
            next_h = (1 - update) * new + update * h

            return next_h, next_h

        last_state, all_state = jax.lax.scan(_step_fn, init=init_state, xs=xs)
        return all_state, last_state


class RNNModel(nn.Module):
    """
    Stacked recurrent model built from multiple GRU layers.

    The output of each GRU layer is passed to the next layer, and the outputs
    from all layers are summed at the end.

    Attributes:
        hidden_dim:
            Hidden size of each GRU layer.
        num_layers:
            Number of stacked GRU layers.
    """

    hidden_dim: int
    num_layers: int

    @nn.compact
    def __call__(self, xs, init_state):
        """
        Args:
            xs:
                Input sequence of shape [seq_len, input_dim].
            init_state:
                Initial hidden state of shape [num_layers, hidden_dim].

        Returns:
            summed_outputs:
                Sum of outputs from all recurrent layers,
                shape [seq_len, hidden_dim].
            states:
                Final hidden state of each layer,
                shape [num_layers, hidden_dim].
        """
        outs, states = [], []

        for layer in range(self.num_layers):
            xs, state = GRU(hidden_dim=self.hidden_dim)(xs, init_state[layer])
            outs.append(xs)
            states.append(state)

        # Sum outputs from all layers, similar to a residual-style aggregation.
        return jnp.array(outs).sum(0), jnp.array(states)


BatchedRNNModel = flax.linen.vmap(
    RNNModel,
    variable_axes={"params": None},
    split_rngs={"params": False},
    axis_name="batch",
)


# ============================================================
# Graph modules
# ============================================================

class CustomWeightGCN(nn.Module):
    """
    Graph layer that directly applies externally supplied edge weights.

    This layer first projects node features and then aggregates them using
    the provided adjacency / weight matrix.

    Attributes:
        c_out:
            Output feature dimensionality.
    """

    c_out: int  # Output feature size

    @nn.compact
    def __call__(self, node_feats, adj_matrix):
        """
        Args:
            node_feats:
                Node features of shape [batch_size, num_nodes, c_in].
            adj_matrix:
                Weighted adjacency matrices of shape
                [batch_size, num_nodes, num_nodes].

        Returns:
            node_feats:
                Updated node features.
            None:
                Placeholder for attention probabilities.
            None:
                Placeholder for attention logits.
        """
        node_feats = nn.Dense(
            features=self.c_out,
            name="projection",
            kernel_init=nn.initializers.glorot_uniform(),
            bias_init=constant(0.0),
        )(node_feats)

        node_feats = jax.lax.batch_matmul(adj_matrix, node_feats)
        return node_feats, None, None


