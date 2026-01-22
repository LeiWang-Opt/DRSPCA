clear;
clc;

%seed = 1;
%rng(seed);

r = 10;
n = 50;
mode = 'l1';
gamma = 0.1;


tol = 1e-3;
maxiter = 2000;


ds = [1000 2000 3000 4000 5000];
num_ds = length(ds);


Time_Theta3 = zeros(1, num_ds);
Time_Theta5 = zeros(1, num_ds);
Time_Theta7 = zeros(1, num_ds);


for i = 1 : 1 : num_ds

    d = ds(i);
    mean_vector_true = zeros(1, d);
    cov_matrix = randn(d, d);
    cov_matrix = (cov_matrix + cov_matrix') / 2;
    [U, S] = eig(cov_matrix);
    cov_matrix_true = U * max(S, 0) * U' / 100;

    mean_vector = mean_vector_true;
    cov_matrix = cov_matrix_true;

    A = mvnrnd(mean_vector, cov_matrix, n);
    A = A - repmat(mean(A, 1), n, 1);
    A = A * n^(-1/2);

    [U, S, V] = svd(A);
    PCAV = V(:, 1 : r);
    initx = PCAV;
    tmp = A * PCAV;
    maxvar = sum(tmp(:) .* tmp(:));
    D = diag(S(1 : min(r, n), 1 : min(r, n)));
    Dsq = D.^2;

    Xinitial.main = PCAV;
    Lu = max(Dsq) * 2;
    Ll = Lu * 0.8;

    opts.tol = tol;
    opts.maxiter = maxiter;
    opts.Ftol = -inf;
    opts.L = Lu;
    opts.x0 = Xinitial;
    opts.mode = mode;
    opts.rho = 1;
    opts.beta = 0.5;
    opts.mu = 0.1;
    
    opts.theta = 0.3;
    fprintf('SMPG: d = %d, theta = %.1f\n', d, opts.theta);
    tic;
    [output_SMPG] = SMPG(A, gamma, opts);
    time = toc;

    Time_Theta3(i) = time;

    opts.theta = 0.5;
    fprintf('SMPG: d = %d, theta = %.1f\n', d, opts.theta);
    tic;
    [output_SMPG] = SMPG(A, gamma, opts);
    time = toc;

    Time_Theta5(i) = time;

    opts.theta = 0.7;
    fprintf('SMPG: d = %d, theta = %.1f\n', d, opts.theta);
    tic;
    [output_SMPG] = SMPG(A, gamma, opts);
    time = toc;

    Time_Theta7(i) = time;

end


%%
Color = linspecer(num_ds);

figure(1);
plot(ds, Time_Theta3, '-o', 'Color', Color(1, :), 'LineWidth', 3, 'MarkerSize', 15);
hold on;
plot(ds, Time_Theta5, '-d', 'Color', Color(2, :), 'LineWidth', 3, 'MarkerSize', 15);
plot(ds, Time_Theta7, '-s', 'Color', Color(3, :), 'LineWidth', 3, 'MarkerSize', 15);
xlabel('Dimension ($d$)', 'Interpreter', 'Latex', 'FontSize', 20);
ylabel('CPU Time (s)', 'Interpreter', 'Latex', 'Fontsize', 20);
set(gca, 'xtick', ds);
xlim('padded');
ylim('padded');
legend('SMPG ($\theta = 0.3$)', 'SMPG ($\theta = 0.5$)', 'SMPG ($\theta = 0.7$)', ...
    'Location', 'Best', 'Interpreter', 'Latex', 'FontSize', 20);
set(gca, 'FontSize', 20);
set(gca, 'FontName', 'Times New Roman');
grid on;
titlename = 'test_theta';
figname = strcat(titlename, '.fig');
epsname = strcat(titlename, '.eps');
savefig(gcf, figname);
saveas(gcf, epsname, 'epsc');


close all;

