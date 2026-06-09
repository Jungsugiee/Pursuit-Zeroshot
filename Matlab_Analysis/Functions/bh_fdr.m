function q = bh_fdr(p)
    p = p(:);
    m = length(p);
    [ps, idx] = sort(p, 'ascend');
    ranks = (1:m)';
    qs = ps .* m ./ ranks;
    qs = flipud(cummin(flipud(qs)));
    qs = min(qs, 1);
    q  = nan(size(p));
    q(idx) = qs;
end
