from __future__ import annotations

from typing import TypedDict

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import orthogonal

from .modules import BatchedRNNModel, CustomWeightGCN


class GCNInput(TypedDict):
    """
    Input container for the graph-based policy.

    Attributes
    ----------
    observation : jax.Array
        Array with shape [batch, seq_len, num_nodes, num_node_features].
    adj_matrix : jax.Array
        Reserved for compatibility. The current implementation constructs
        graph structure internally from affordance-like target scores.
    """

    observation: jax.Array
    adj_matrix: jax.Array


class GCNRNNActorCritic(nn.Module):
    """
    Graph-based recurrent actor-critic model.

    Notes
    -----
    This implementation preserves the original execution order used during
    training so that pretrained checkpoints remain compatible.

    High-level pipeline
    -------------------
    1. Compute affordance scores with an MLP (`affordance_mlp`)
    2. Encode node features with either:
       - `CustomWeightGCN`
       - an MLP fallback when `graph_type == "withoutGCN"`
    3. Integrate temporal information with `BatchedRNNModel`
    4. Produce policy and value outputs with actor / critic heads
    """

    num_actions: int
    node_out: int = 64
    rnn_hidden_dim: int = 512
    rnn_num_layers: int = 1
    head_hidden_dim: int = 28
    attn_activation: str = None
    evaluation: bool = False
    num_heads: int = 1
    graph_type: str = None
    init_weight_scale: float = 3.0
    temperature: float = 1.0
    task_type: str = None
    swap_two_prey_edges: bool = False

    @nn.compact
    def __call__(
        self,
        inputs: GCNInput,
        hidden: jax.Array,
        key: jax.Array = None,
    ) -> tuple[distrax.MultivariateNormalDiag, jax.Array, jax.Array]:
        """
        Run the model.

        Parameters
        ----------
        inputs : GCNInput
            Input dictionary containing `observation`.
        hidden : jax.Array
            Initial recurrent hidden state with shape
            [B, rnn_num_layers, rnn_hidden_dim].
        key : jax.Array, optional
            PRNG key used by graph attention modules.

        Returns
        -------
        tuple
            During training mode (`evaluation=False`):
                dist, values, new_hidden, aux

            During evaluation mode (`evaluation=True`):
                dist, values, new_hidden, aux

            where `aux` contains data for evluation.
        """
        B, S, num_node, num_node_features = inputs["observation"].shape

        # --------------------------------------------------
        # 1) Build submodules
        # --------------------------------------------------
        affordance_mlp = self._build_affordance_mlp()
        graph_encoder = self._build_graph_encoder()
        rnn_core = self._build_rnn_core()
        actor = self._build_actor_head()
        critic = self._build_critic_head()

        # --------------------------------------------------
        # 2) Flatten batch and time for node-wise processing
        # --------------------------------------------------
        x = self._reshape_inputs(inputs, B, S, num_node, num_node_features)

        # --------------------------------------------------
        # 3) Compute node-wise affordance scores
        # --------------------------------------------------
        adj_input, mask = self._compute_target_scores(
            affordance_mlp=affordance_mlp,
            x=x,
            B=B,
            S=S,
            num_node=num_node,
        )

        # --------------------------------------------------
        # 4) Build graph / adjacency structure
        # --------------------------------------------------
        modified_adj_matrix, attn_prob, target_rank = self._build_graph_structure(
            x=x,
            adj_input=adj_input,
            mask=mask,
            B=B,
            S=S,
            num_node=num_node,
        )
        # test for swapping two prey edges
        if self.swap_two_prey_edges:
            modified_adj_matrix = self._swap_two_prey_edges(modified_adj_matrix, mask)
        # --------------------------------------------------
        # 5) Encode graph features
        # --------------------------------------------------
        gat_emb = self._encode_graph(
            x=x,
            graph_encoder=graph_encoder,
            modified_adj_matrix=modified_adj_matrix
        )

        # --------------------------------------------------
        # 6) Temporal integration with recurrent core
        # --------------------------------------------------
        graph_out, new_hidden = self._run_recurrent_core(
            gat_emb=gat_emb,
            hidden=hidden,
            B=B,
            S=S,
            rnn_core=rnn_core,
        )

        # --------------------------------------------------
        # 7) Actor-Critic outputs
        # --------------------------------------------------
        dist, values, actor_mean, actor_logstd = self._compute_actor_critic_outputs(
            graph_out=graph_out,
            actor=actor,
            critic=critic,
        )

        # --------------------------------------------------
        # 8) Format outputs
        # --------------------------------------------------
        return self._format_outputs(
            dist=dist,
            values=values,
            new_hidden=new_hidden,
            modified_adj_matrix=modified_adj_matrix,
            attn_prob=attn_prob,
            mask=mask,
            adj_input=adj_input,
            target_rank=target_rank,
            actor_mean=actor_mean,
            actor_logstd=actor_logstd,
        )

    # ==================================================
    # Module builders
    # ==================================================

    def _build_affordance_mlp(self) -> nn.Module:
        """
        Build the node-wise affordance score MLP.

        Returns
        -------
        nn.Module
            MLP that maps node features to a scalar affordance-like score.
        """
        target_score_output = 1

        return nn.Sequential(
            [
                nn.Dense(
                    64,
                    kernel_init=scaled_normal(self.init_weight_scale),
                    bias_init=nn.initializers.zeros,
                ),
                nn.relu,
                nn.Dense(
                    target_score_output,
                    kernel_init=scaled_normal(self.init_weight_scale),
                    bias_init=nn.initializers.zeros,
                ),
            ]
        )

    def _build_graph_encoder(self) -> nn.Module:
        """
        Build the graph encoder.

        Returns
        -------
        nn.Module
            Graph encoder module. When `graph_type == "withoutGCN"`,
            an MLP fallback is used instead of graph convolution.
        """
        if self.graph_type == "GCN":
            return CustomWeightGCN(c_out=self.node_out)

        if self.graph_type == "withoutGCN":
            return nn.Sequential(
                [
                    nn.Dense(
                        64,
                        kernel_init=scaled_normal(self.init_weight_scale),
                        bias_init=nn.initializers.zeros,
                    ),
                    nn.relu,
                ]
            )

        raise ValueError(f"Unsupported graph_type: {self.graph_type}")

    def _build_rnn_core(self) -> nn.Module:
        """
        Build the recurrent core.

        Returns
        -------
        nn.Module
            Recurrent sequence model.
        """
        return BatchedRNNModel(self.rnn_hidden_dim, self.rnn_num_layers)

    def _build_actor_head(self) -> nn.Module:
        """
        Build the actor head.

        Returns
        -------
        nn.Module
            Actor MLP producing action means.
        """
        return nn.Sequential(
            [
                nn.Dense(self.head_hidden_dim, kernel_init=orthogonal(2)),
                nn.relu,
                nn.Dense(self.num_actions, kernel_init=orthogonal(0.01)),
            ]
        )

    def _build_critic_head(self) -> nn.Module:
        """
        Build the critic head.

        Returns
        -------
        nn.Module
            Critic MLP producing scalar value estimates.
        """
        return nn.Sequential(
            [
                nn.Dense(self.head_hidden_dim, kernel_init=orthogonal(2)),
                nn.tanh,
                nn.Dense(1, kernel_init=orthogonal(1.0)),
            ]
        )

    # ==================================================
    # Core computation blocks
    # ==================================================

    def _reshape_inputs(
        self,
        inputs: GCNInput,
        B: int,
        S: int,
        num_node: int,
        num_node_features: int,
    ) -> jax.Array:
        """
        Flatten batch and sequence dimensions for node-wise processing.

        Parameters
        ----------
        inputs : GCNInput
            Input dictionary containing observations.
        B : int
            Batch size.
        S : int
            Sequence length.
        num_node : int
            Number of graph nodes.
        num_node_features : int
            Number of node features.

        Returns
        -------
        jax.Array
            Reshaped node tensor with shape [B * S, num_node, num_node_features].
        """
        return inputs["observation"].reshape(B * S, num_node, num_node_features)

    def _compute_target_scores(
        self,
        affordance_mlp: nn.Module,
        x: jax.Array,
        B: int,
        S: int,
        num_node: int,
    ) -> tuple[jax.Array, jax.Array]:
        """
        Compute affordance scores and the valid-prey mask.

        Parameters
        ----------
        affordance_mlp : nn.Module
            Node-wise MLP for target scoring.
        x : jax.Array
            Node feature with shape [B * S, num_node, num_node_features].
        B : int
            Batch size.
        S : int
            Sequence length.
        num_node : int
            Number of graph nodes.

        Returns
        -------
        tuple[jax.Array, jax.Array]
            adj_input :
                Affordance target scores with shape [B * S, num_node].
            mask :
                Valid-prey mask with shape [B * S, num_node].
        """
        adj_input = affordance_mlp(x)
        adj_input = adj_input.reshape(B * S, num_node)
        mask = self._create_mask(x)
        return adj_input, mask

    def _build_graph_structure(
        self,
        x: jax.Array,
        adj_input: jax.Array,
        mask: jax.Array,
        B: int,
        S: int,
        num_node: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """
        Construct graph connectivity from target scores.

        This method preserves the original legacy branching logic:
        - `withoutGCN`: no graph adjacency is built; 
        - other graph types: adjacency is built from either `parallel_softmax`
          or `rankmax`.

        Parameters
        ----------
        x : jax.Array
            Node feature tensor.
        adj_input : jax.Array
            Target score tensor.
        mask : jax.Array
            Valid-prey mask.
        B : int
            Batch size.
        S : int
            Sequence length.
        num_node : int
            Number of graph nodes.

        Returns
        -------
        tuple[jax.Array, jax.Array, jax.Array]
            modified_adj_matrix :
                Graph connectivity or soft target weights.
            attn_prob :
                Intermediate attention logits / values.
            target_rank :
                Selected or soft target assignment.
        """
        if self.graph_type != "withoutGCN":
            adj_matrix = jnp.zeros([B * S, num_node, num_node])

            if self.attn_activation == "parallel_softmax":
                attn_prob = jnp.where(mask, adj_input, -1e9)
                target_rank = jax.nn.softmax(
                    attn_prob[:, 1:] / self.temperature,
                    axis=-1,
                )

                if self.task_type == "pred":
                    # Original task-specific behavior:
                    # penalize the minimum-valued prey.
                    prey_value = x[..., 2]
                    min_arg = jnp.argmin(prey_value, axis=1)
                    target_rank = target_rank.at[:, min_arg - 1].set(-0.1)

                modified_adj_matrix = jax.vmap(self._generate_adj_matrix)(
                    adj_matrix, target_rank
                )

            elif self.attn_activation == "rankmax":
                attn_prob = x[:, 1:, 2]
                target_rank = jnp.argmax(attn_prob, axis=-1, keepdims=True)
                target_rank = target_rank + 1
                target_rank = target_rank.reshape(B * S, -1)

                modified_adj_matrix = jax.vmap(self._generate_adj_matrix)(
                    adj_matrix, target_rank[..., None]
                )

            else:
                raise ValueError(
                    f"Unsupported attn_activation for graph mode: {self.attn_activation}"
                )

        else:
            # MLP-only fallback:
            # no explicit graph is built; instead, soft weights are appended
            # to node features downstream.
            attn_prob = jnp.where(mask, adj_input, -1e9)
            modified_adj_matrix = jax.nn.softmax(attn_prob, axis=-1)
            if self.task_type == "pred":
                prey_value = x[..., 2]
                min_arg = jnp.argmin(prey_value, axis=1)
                modified_adj_matrix = modified_adj_matrix.at[
                    jnp.arange(modified_adj_matrix.shape[0]), min_arg
                ].set(-0.1)

            modified_adj_matrix = jnp.expand_dims(modified_adj_matrix, axis=-1)
            target_rank = modified_adj_matrix

        return modified_adj_matrix, attn_prob, target_rank

    def _encode_graph(
        self,
        x: jax.Array,
        graph_encoder: nn.Module,
        modified_adj_matrix: jax.Array,
    ) -> jax.Array:
        """
        Encode graph/node features.

        Parameters
        ----------
        x : jax.Array
            Node feature tensor.
        graph_encoder : nn.Module
            Graph encoder or MLP fallback.
        modified_adj_matrix : jax.Array
            Graph connectivity or soft target weights.

        Returns
        -------
        jax.Array
            Encoded node representation.
        """
        if self.graph_type == "withoutGCN":
            x = jnp.concatenate([x, modified_adj_matrix], axis=-1)
            gat_emb = graph_encoder(x)
        else:
            gat_emb, _, _ = graph_encoder(x, modified_adj_matrix)

        return gat_emb

    def _run_recurrent_core(
        self,
        gat_emb: jax.Array,
        hidden: jax.Array,
        B: int,
        S: int,
        rnn_core: nn.Module,
    ) -> tuple[jax.Array, jax.Array]:
        """
        Run the recurrent core over graph embeddings.

        Parameters
        ----------
        gat_emb : jax.Array
            Encoded graph features.
        hidden : jax.Array
            Initial hidden state.
        B : int
            Batch size.
        S : int
            Sequence length.
        rnn_core : nn.Module
            Recurrent core.

        Returns
        -------
        tuple[jax.Array, jax.Array]
            graph_out :
                Recurrent output features.
            new_hidden :
                Updated hidden state.
        """
        out = gat_emb.reshape(B, S, -1)
        return rnn_core(out, hidden)

    def _compute_actor_critic_outputs(
        self,
        graph_out: jax.Array,
        actor: nn.Module,
        critic: nn.Module,
    ) -> tuple[distrax.MultivariateNormalDiag, jax.Array, jax.Array, jax.Array]:
        """
        Compute policy and value outputs.

        Parameters
        ----------
        graph_out : jax.Array
            Recurrent output features.
        actor : nn.Module
            Actor head.
        critic : nn.Module
            Critic head.

        Returns
        -------
        tuple
            dist :
                Action distribution.
            values :
                Value estimate tensor.
            actor_mean :
                Mean action tensor.
            actor_logstd :
                Learned log standard deviation.
        """
        actor_mean = actor(graph_out)

        # Parameter name is intentionally preserved for checkpoint compatibility.
        actor_logstd = self.param(
            "log_std",
            nn.initializers.zeros,
            (self.num_actions,),
        )

        dist = distrax.MultivariateNormalDiag(actor_mean, jnp.exp(actor_logstd))
        values = critic(graph_out)

        return dist, values, actor_mean, actor_logstd

    def _format_outputs(
        self,
        dist: distrax.MultivariateNormalDiag,
        values: jax.Array,
        new_hidden: jax.Array,
        modified_adj_matrix: jax.Array,
        attn_prob: jax.Array,
        mask: jax.Array,
        adj_input: jax.Array,
        target_rank: jax.Array,
        actor_mean: jax.Array,
        actor_logstd: jax.Array,
    ):
        """
        Format outputs for training or evaluation mode.

        Parameters
        ----------
        dist : distrax.MultivariateNormalDiag
            Action distribution.
        values : jax.Array
            Value tensor with trailing singleton dimension.
        new_hidden : jax.Array
            Updated recurrent hidden state.
        modified_adj_matrix : jax.Array
            Graph connectivity or soft target weights.
        attn_prob : jax.Array
            Intermediate attention logits / values.
        mask : jax.Array
            Valid-prey mask.
        adj_input : jax.Array
            Target score tensor.
        target_rank : jax.Array
            Selected or soft target assignment.
        actor_mean : jax.Array
            Mean action tensor.
        actor_logstd : jax.Array
            Log standard deviation parameter.

        Returns
        -------
        tuple
            Output tuple matching the original training / evaluation interface.
        """
        if self.evaluation:
            aux = {
                "modified_adj_matrix": modified_adj_matrix,
                "attn_prob": attn_prob,
                "mask": mask,
                "adj_input": adj_input,
                "target_rank": target_rank,
                "actor_mean": actor_mean,
                "actor_logstd": actor_logstd,
            }
            return (
                dist,
                jnp.squeeze(values, axis=-1),
                new_hidden,
                aux,
            )

        aux = {
            "modified_adj_matrix": modified_adj_matrix,
        }
        return (
            dist,
            jnp.squeeze(values, axis=-1),
            new_hidden,
            aux,
        )

    # ==================================================
    # Utility methods preserved from legacy implementation
    # ==================================================

    def initialize_carry(self, batch_size: int) -> jax.Array:
        """
        Initialize the recurrent hidden state.

        Parameters
        ----------
        batch_size : int
            Number of parallel environments / sequences.

        Returns
        -------
        jax.Array
            Zero-initialized hidden state with shape
            [batch_size, rnn_num_layers, rnn_hidden_dim].
        """
        return jnp.zeros((batch_size, self.rnn_num_layers, self.rnn_hidden_dim))

    def _generate_adj_matrix(self, adj_mat: jax.Array, indices: jax.Array) -> jax.Array:
        """
        Generate an adjacency matrix according to the selected attention mode.

        For `rankmax`, a one-hot symmetric edge is created between the agent
        node (0) and the selected prey node.

        For `parallel_softmax`, agent-prey edge weights are filled with
        continuous values.

        Parameters
        ----------
        adj_mat : jax.Array
            Adjacency matrix with shape [num_node, num_node].
        indices : jax.Array
            Selected prey index or vector of edge weights, depending on
            `attn_activation`.

        Returns
        -------
        jax.Array
            Updated adjacency matrix.
        """
        if self.attn_activation == "rankmax":
            adj_mat = adj_mat.at[0, indices].set(1.0)
            adj_mat = adj_mat.at[indices, 0].set(1.0)

        elif self.attn_activation == "parallel_softmax":
            adj_mat = adj_mat.at[0, 1:].set(indices)
            adj_mat = adj_mat.at[1:, 0].set(indices)
            adj_mat = adj_mat.at[0, 0].set(0.0)

        return adj_mat

    def _create_mask(self, x: jax.Array) -> jax.Array:
        """
        Create a validity mask for prey nodes.

        Nodes with all-zero features are treated as invalid / padded.
        The agent node (index 0) is explicitly excluded from target selection.

        Parameters
        ----------
        x : jax.Array
            Array with shape [batch, num_node, num_node_features].

        Returns
        -------
        jax.Array
            Mask with shape [batch, num_node], where:
            - 1 indicates a valid prey node
            - 0 indicates invalid nodes and the agent node
        """
        feature_sums = jnp.sum(x, axis=-1)
        mask = (feature_sums != 0).astype(jnp.float32)
        return mask.at[:, 0].set(0)
    def _swap_two_prey_edges(self, adj, mask):
        def swap_one(a, valid):
            valid = valid.astype(jnp.bool_)
            valid = valid.at[0].set(False)

            ids = jnp.arange(a.shape[0])
            first = jnp.min(jnp.where(valid, ids, a.shape[0]))
            last = jnp.max(jnp.where(valid, ids, -1))

            do_swap = jnp.sum(valid) == 2

            perm = jnp.where(
                do_swap & (ids == first),
                last,
                jnp.where(do_swap & (ids == last), first, ids),
            )

            return a[perm[:, None], perm[None, :]]

        return jax.vmap(swap_one)(adj, mask)

def scaled_normal(stddev: float):
    """
    Return a normal initializer with configurable standard deviation.

    This helper is preserved as-is because changing initialization behavior
    could affect parameter creation and checkpoint compatibility.

    Parameters
    ----------
    stddev : float
        Standard deviation of the normal initializer.

    Returns
    -------
    callable
        Flax normal initializer.
    """
    return nn.initializers.normal(stddev)