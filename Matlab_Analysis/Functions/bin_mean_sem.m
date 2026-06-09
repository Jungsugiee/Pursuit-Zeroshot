
function [mu, sem] = bin_mean_sem(variable, spikes, numBin, minVal, maxVal, dt)
    edges = linspace(minVal, maxVal, numBin + 1);
    mu  = nan(numBin, 1);
    sem = nan(numBin, 1);
    for n = 1:numBin
        if n < numBin
            sel = variable >= edges(n) & variable <  edges(n+1);
        else
            sel = variable >= edges(n) & variable <= edges(n+1);
        end
        sp = spikes(sel);
        if ~isempty(sp)
            mu(n) = mean(sp) / dt;
            if numel(sp) > 1, sem(n) = std(sp) / sqrt(numel(sp)) / dt; else, sem(n) = 0; end
        end
    end
end

