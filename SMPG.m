function [output] = SMPG(A, gamma, opts)

    % Specify the initial point
    if isfield(opts, 'x0') && (~isempty(opts.x0))
        [n, p] = size(opts.x0.main);
        x0 = opts.x0;
    elseif isfield(opts, 'dim')
        n = opts.dim(1);
        p = opts.dim(2);
        if n < p
            error('Column size should be no less than the size of row. Please check the dimensions of the opts.dim.') % 否定句, n\& p的具体含义
        end
        [x0, ~] = qr(randn(n, p), 0);
    else
        error('No initial point, and the size of initial point is not specified')
    end

    % Options for tolerence
    if ~isfield(opts,'tol') 
        tol = 1e-6;
    else
        tol = opts.tol;
    end
    
    if ~isfield(opts, 'maxiter')
        maxiter = 3000;
    else
        maxiter = opts.maxiter;
    end

    if ~isfield(opts, 'L') 
        L = 1;
    else
        L = opts.L;
    end

    if ~isfield(opts, 'rho') 
        rho = 1;
    else
        rho = opts.rho;
    end

    if ~isfield(opts, 'beta') 
        beta = 0.5;
    else
        beta = opts.beta;
    end

    if ~isfield(opts, 'mu') 
        mu = 0.01;
    else
        mu = opts.mu;
    end

    if ~isfield(opts, 'theta') 
        theta = 0.5;
    else
        theta = opts.theta;
    end

    if ~isfield(opts, 'mode') 
        mode = 'l1';
    else
        mode = opts.mode;
    end

    % Parameters for line search
    upsilon = 0.0001;

    % Functions for the optimization problem
    gfhandle = @(x, mu) grad(x, A, rho, mu);
    fcalJ = @calJ;
    if strcmp(mode, 'l1')
        fhandle = @(x, mu) func_l1(x, A, gamma, rho, mu);
        fprox = @prox_l1;
    end
    if strcmp(mode, 'l21')
        fhandle = @(x, mu) func_l21(x, A, gamma, rho, mu);
        fprox = @prox_l21;
    end

    
    % Functions for the manifold
    fcalA = @calA;
    fcalAstar = @calAstar;
    
    xinitial = x0;
    [xopt, fs, Ds] = solver(fhandle, gfhandle, fcalA, fcalAstar, fprox, fcalJ, xinitial, L, tol, upsilon, beta, mu, theta, maxiter, gamma);
    
    if strcmp(mode, 'l1')
        xopt.main(abs(xopt.main) < 1e-5) = 0;
        sparsity = sum(sum(abs(xopt.main) < 1e-5)) / (n * p);
    end

    if strcmp(mode, 'l21')
        norm_row = vecnorm(xopt.main, 2, 2);
        inact_set = (norm_row < 1e-3);
        xopt.main(inact_set, :) = 0;
        sparsity = nnz(inact_set) / n;
    end

    xopt = xopt.main;
    iter = length(fs);
    fopt = fs(end);
    nD = Ds(end);

    output.xopt = xopt;
    output.iter = iter;
    output.fopt = fopt;
    output.spar = sparsity;
    output.nD = nD;
    output.fvals = fs;

end


function [output, x] = func_l1(x, A, gamma, rho, mu)
    
    x.Ax = A * x.main;
    norm_Axs = norm(x.Ax, 'fro')^2;
    norm_As = norm(A, 'fro')^2;
    x.trace = norm_As - norm_Axs;
    output = x.trace + gamma * sum(abs(x.main(:)));

    if x.trace >= mu / 2
        output = output + 2 * rho * (x.trace)^(1/2);
    else
        output = output + 2 * rho * ((x.trace)^2 / mu + mu / 4)^(1/2);
    end

end


function [output, x] = func_l21(x, A, gamma, rho, mu)
    
    x.Ax = A * x.main;
    norm_Axs = norm(x.Ax, 'fro')^2;
    norm_As = norm(A, 'fro')^2;
    x.trace = norm_As - norm_Axs;
    output = x.trace + 2 * rho * (x.trace + mu)^(1/2) + gamma * sum(vecnorm(x.main, 2, 2));

end


function output = grad(x, A, rho, mu)
    
    gfx = - 2 * (A' * x.Ax);

    if x.trace >= mu / 2
        gfx = gfx + rho * (x.trace)^(-1/2) * gfx;
    else
        gfx = gfx + rho * ((x.trace)^2 / mu + mu / 4)^(-1/2) * 2 * x.trace / mu * gfx;
    end
    tmp = gfx' * x.main;
    output = gfx - x.main * ((tmp + tmp') / 2);

end


function output = prox_l1(X, t, gamma)
    output = min(0, X + t * gamma) + max(0, X - t * gamma);
end


function output = prox_l21(X, t, lambda)
    
    %proximal mapping of L_21 norm
    [~, r] = size(X);  
    nr = vecnorm(X, 2, 2);
    a =  nr - t * lambda;
    if r < 15
        Act_set = double(a > 0);
    else
        Act_set = (a > 0);
    end
    Act_set = repmat(Act_set, 1, r);
    
    output = Act_set .* (1 - t * lambda ./ nr) .* X;

end


function [xopt, fs, Ds] = solver(fhandle, gfhandle, fcalA, fcalAstar, fprox, fcalJ, x0, L, tol, upsilon, beta, mu, theta, maxiter, gamma)
    
    err = inf;
    x1 = x0;
    x2 = x1; 
    fs = []; 
    Ds = [];

    [f1, x1] = fhandle(x1, mu);
    gf1 = gfhandle(x1, mu);

    t = 1 / L;

    iter = 0;
    fs(iter + 1) = f1;
    [~, p] = size(x0.main);
    Vinitial = zeros(p, p);
    totalbt = 0;
    innertol = max(1e-13, min(1e-11, 1e-3 * sqrt(tol) * t^2));

    for iter = 1 : 1 : maxiter
        
        %t = mu / L;
        [V, Vinitial, inneriter] = finddir(x1, gf1, t, fcalA, fcalAstar, fprox, fcalJ, gamma, Vinitial, innertol);

        norm_V = norm(V, 'fro');
        if norm_V <= tol && mu <= tol
            break;
        end

        if norm_V <= mu
            
            mu = theta * mu;
            [f1, x1] = fhandle(x1, mu);
            gf1 = gfhandle(x1, mu);
            
            fs(iter) = f1;
            %fprintf('update, iter:%d, mu:%f\n', iter, mu);

        else

            alpha = 1;
            x2 = R(x1, alpha * V);
            [f2, x2] = fhandle(x2, mu);
            btiter = 0;
            while(f2 > f1 - upsilon * alpha * norm_V^2 && btiter < 3)
                alpha = alpha * beta;
                x2 = R(x1, alpha * V);
                [f2, x2] = fhandle(x2, mu);
                btiter = btiter + 1;
                totalbt = totalbt + 1;
            end
            fs(iter) = f2;
            if(btiter == 3)
                innertol = max(innertol * 1e-2, 1e-20);
            end
            gf2 = gfhandle(x2, mu);

            err = norm_V;
            
            Ds(iter) = norm(V, 'fro');
            x1 = x2; 
            f1 = f2; 
            gf1 = gf2;
   
        end

    end

    %fprintf('SMPG  iter:%d, f:%e, err:%e\n', iter, f1, err);
    xopt = x2;
end


function output = R(x, eta)
    [Q, R] = qr(x.main + eta, 0);
    [U, ~, V] = svd(R);
    output.main = Q * (U * V');
end


% compute E(Lambda)
function ELambda = E(Lambda, BLambda, x, gfx, t, fcalA, fcalAstar, fprox, fcalJ, zeta)
    if(length(BLambda) == 0)
        BLambda = x - t * (gfx - fcalAstar(Lambda, x));
    end
    DLambda = fprox(BLambda, t, zeta) - x;
    ELambda = fcalA(DLambda, x);
end

% compute calG(Lambda)[d]
function GLambdad = GLd(Lambda, d, BLambda, Blocks, x, gfx, t, fcalA, fcalAstar, fprox, fcalJ, zeta)
        GLambdad = t * fcalA(fcalJ(BLambda, fcalAstar(d, x), t, zeta), x);
end


% Use semi-Newton to solve the subproblem and find the search direction
function [output, Lambda, inneriter] = finddir(xx, gfx, t, fcalA, fcalAstar, fprox, fcalJ, zeta, x0, innertol)
    x = xx.main;
    lambda = 0.2;
    nu = 0.99;
    tau = 0.1;
    eta1 = 0.2; 
    eta2 = 0.75;
    omega1 = 3; 
    omega2 = 5;
    alpha = 0.1;
    beta = 1 / alpha / 100;
    [n, p] = size(x);
    
    z = x0;
    BLambda = x - t * (gfx - fcalAstar(z, x));
    Fz = E(z, BLambda, x, gfx, t, fcalA, fcalAstar, fprox, fcalJ, zeta);
    
    nFz = norm(Fz, 'fro');
    nnls = 5;
    xi = zeros(nnls, 1);% for non-monotonic linesearch
    xi(nnls) = nFz;
    maxiter = 1000;
    times = 0;
    Blocks = cell(p, 1);
    for times = 0 : 1 : maxiter
        iota = lambda * max(min(nFz, 0.1), 1e-11);
        Axhandle = @(d) GLd(z, d, BLambda, Blocks, x, gfx, t, fcalA, fcalAstar, fprox, fcalJ, zeta) + iota * d;
        [d, CGiter] = myCG(Axhandle, -Fz, tau, lambda * nFz, 30); % update d
        u = z + d;
        Fu = E(u, [], x, gfx, t, fcalA, fcalAstar, fprox, fcalJ, zeta); 
        nFu = norm(Fu, 'fro');
        
        if(nFu < nu * max(xi))
            z = u;
            Fz = Fu;
            nFz = nFu;
            xi(mod(times, nnls) + 1) = nFz;
            status = 'success';
        else
            rho = - sum(Fu(:) .* d(:)) / norm(d, 'fro')^2;
            if(rho >= eta1)
                v = z - sum(sum(Fu .* (z - u))) / nFu^2 * Fu;
                Fv = E(v, [], x, gfx, t, fcalA, fcalAstar, fprox, fcalJ, zeta);
                nFv = norm(Fv, 'fro');
                if(nFv <= nFz)
                    z = v;
                    Fz = Fv;
                    nFz = nFv;
                    status = 'safegard success projection';
                else
                    z = z - beta * Fz;
                    Fz = E(z, [], x, gfx, t, fcalA, fcalAstar, fprox, fcalJ, zeta);
                    nFz = norm(Fz, 'fro');
                    status = 'safegard success fixed-point';
                end
            else
%                 fprintf('unsuccessful step\n');
                status = 'safegard unsuccess';
            end
            if(rho >= eta2)
                lambda = max(lambda / 4, 1e-5);
            elseif(rho >= eta1)
                lambda = (1 + omega1) / 2 * lambda;
            else
                lambda = (omega1 + omega2) / 2 * lambda;
            end
        end
        BLambda = x - t * (gfx - fcalAstar(z, x));
%         fprintf(['iter:%d, nFz:%e, xi:%f, ' status '\n'], times, nFz, max(xi));
        
        if nFz^2 <= innertol
            break;
        end
        %times = times + 1;
    end
    Lambda = z;
    inneriter = times;
    output = fprox(BLambda, t, zeta) - x;
end


function output = calA(Z, U) % U \in St(p, n)
    tmp = Z' * U;
    output = tmp + tmp';
end


function output = calAstar(Lambda, U) % U \in St(p, n)
    output = U * (Lambda + Lambda');
end


function output = calJ(y, eta, t, gamma)
    output = (abs(y) > gamma * t) .* eta;
end


function [output, k] = myCG(Axhandle, b, tau, lambdanFz, maxiter)
    x = zeros(size(b));
    r = b;
    p = r;
    k = 0;
    while(norm(r, 'fro') > tau * min(lambdanFz * norm(x, 'fro'), 1) && k < maxiter)
        Ap = Axhandle(p);
        alpha = r(:)' * r(:) / (p(:)' * Ap(:));
        x = x + alpha * p;
        rr0 = r(:)' * r(:);
        r = r - alpha * Ap;
        beta = r(:)' * r(:) / rr0;
        p = r + beta * p;
        k = k + 1;
    end
    output = x;
end
