function [acc_A, acc_B] = run_cross_decoder_chunked( ...
        psths, updated_data, idx_2prey, smooth_window, neural_lag, ...
        capture_radius, mode, edges, num_bins, min_samples_per_bin, n_chunks)
    % Splits 2-prey trials into n_chunks groups, runs the cross-decoder
    % independently per chunk, and stacks per-chunk accuracy into matrices.
    rng(0);
    n_trials = numel(idx_2prey);
    perm = randperm(n_trials);
    chunk_id = mod(0:n_trials-1, n_chunks) + 1;
    chunk_id = chunk_id(perm);

    acc_A = nan(n_chunks, num_bins);
    acc_B = nan(n_chunks, num_bins);

    for c = 1:n_chunks
        sel = idx_2prey(chunk_id == c);
        [X_P1, Y_P1, X_P2, Y_P2] = build_feature_set( ...
            psths, updated_data, sel, ...
            smooth_window, neural_lag, capture_radius, mode, edges);
        [a, b] = run_cross_decoder(X_P1, Y_P1, X_P2, Y_P2, ...
                                   num_bins, min_samples_per_bin);
        acc_A(c, :) = a;
        acc_B(c, :) = b;
    end
end
