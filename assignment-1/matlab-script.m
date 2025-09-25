%% Engineers 4.0
% ANN example for classification in Matlab
% Breast cancer dataset

%% Clear the workspace
  clearvars
  clc

%% Load the breast cancer dataset
load ('BreastCancerDataset.mat')

%% Define input and output variables:
x = Input';
t = Output';

%% Normalize the input
[x,ps]=mapminmax(x); % 'mapminmax' is a function in MATLAB's Neural Network Toolbox, which scales and shifts the values in the input data x to be within the range [0, 1]. x_scaled = {xâˆ’min(x)}/{max(x)âˆ’min(x)}
                     % If you want to normalize the input data 'x' to the range [-1, 1], use [x, ps] = mapminmax(x, -1, 1).

%% Choose a Training Function
% For a list of all training functions type: help nntrain
% 'trainlm' is usually fastest.
% 'trainbr' takes longer but may be better for challenging problems.
% 'trainscg' uses less memory. Suitable in low memory situations.
trainFcn = 'trainscg';  % Scaled conjugate gradient backpropagation.

%% Create a Pattern Recognition Network
% Single hidden layer NN
hiddenLayerSize = 10; % check for different number of hidden layer neurons
net = patternnet(hiddenLayerSize, trainFcn);

% Two hidden layer NN
% hiddenLayerSize1 = 22;
% hiddenLayerSize2 = 20;
% net = patternnet([hiddenLayerSize1 hiddenLayerSize2], trainFcn);

% Three hidden layer NN
% hiddenLayerSize1 = 15;
% hiddenLayerSize2 = 20;
% hiddenLayerSize3 = 25;
% net = patternnet([hiddenLayerSize1 hiddenLayerSize2 hiddenLayerSize3], trainFcn);

%% Division of Data for Training, Validation, Testing
net.divideParam.trainRatio = 70/100; % Training set
net.divideParam.valRatio = 15/100;  % Validation set
net.divideParam.testRatio = 15/100; % Test set

%% Train the Network
[net,tr] = train(net,x,t);

%% Test the Network with a new dataset (we do not have new testset in this example)
% y = net(x);
% e = gsubtract(t,y);
% performance = perform(net,t,y)
% tind = vec2ind(t);
% yind = vec2ind(y);
% percentErrors = sum(tind ~= yind)/numel(tind);

%% View the Network
view(net)
