function [f, df, hessian] = glm_model_(param, data)
% Poisson GLM objective with L2 regularization
    X = data{1};
    Y = reshape(data{2}, [], 1);
    u = X * param;
    rate = exp(u);
    alpha = 1;  % L2 weight
    f = sum(rate - Y.*u) + 0.5*alpha*sum(param.^2);
    df = real(X' * (rate - Y) + alpha*param);
    hessian = bsxfun(@times, rate, X)' * X + alpha*eye(numel(param));
end