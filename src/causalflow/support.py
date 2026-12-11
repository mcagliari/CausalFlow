'''

module for checking support 


'''
import numpy as np

import copy
import warnings
import torch
from nflows import transforms, distributions, flows
from torch import optim
from torch.nn.utils.clip_grad import clip_grad_norm_
from tqdm.auto import tqdm
from sbi.utils.sbiutils import standardizing_transform

from . import study as Study


class Support(object): 
    def __init__(self, device=None): 
        ''' Class for support. 
        '''
        if device is None:
            self.device = torch.device('cpu')
        else:
            self.device = device

        self.flow_support = None 
        self._flow = None
        # loss per epoch of the last `_train` call (see there)
        self.train_history = None 
    
    def check_support(self, X, Nsample=10000, threshold=0.95, return_support=False): 
        ''' check support for covariates X

        args: 
            X: NxD_x dimensional array

        kwargs: 
            Nsample: int specifying the number of samples.

            threshold: float between [0, 1], specifying the threshold. 

            return_support: bool, If True return the support percentiles instead of a boolean 
                array specifying whether X is in support. 
        '''
        # check that there is a flow 
        if self.flow_support is None: 
            raise ValueError('Either train or load the support flow that estimates p(X)') 

        X = np.atleast_2d(X)
        
        # check support
        with torch.no_grad(): 
            logpX = np.array(self.flow_support.log_prob(
                torch.tensor(X, dtype=torch.float32).to(self.device)).detach().cpu())
                
            _, logps = self.flow_support.sample_and_log_prob(Nsample)
            logps = np.array(logps.detach().cpu())
        
        support = np.zeros(X.shape[0])
        for i in range(X.shape[0]): 
            support[i] = np.mean(logpX[i] < logps)
            
        if return_support: 
            return support
        else: 
            return (support < threshold)

    def train(self, X, inverse_cdf=False, batch_size=50,
              learning_rate=5e-4, num_iter=300, clip_max_norm=5, seed=0,
              verbose=False): 
        ''' Train a normalizing flow by providing the outcome, Y, and
        covariates, X. This function is a wrapper for `_train` and overwrites
        self.flow_support

        args: 
            Y: N x D_y array specifying the outcomes. N is the number of data
                points and D_y is the dimensionality of the outcome.

            X: N x D_x array specifying the covariates N is the number of data
                points and D_x is the dimensionality of the outcome.
        
        kwargs: 

            batch_size: int specifyin the training data batch size
                during training (Default: 50)

            learning_rate: float, specifying the learning rate used for
                training (Default: 5e-4) 

            clip_max_norm: float, clip gradients 

            verbose: bool, If True the function will print informative messages
                during the training.
        '''
        if self.flow_support is not None: 
            warnings.warn("Overwriting existing flow_support. clt+c if you don't want to do this")

        flow, _ = self._train(X, inverse_cdf=inverse_cdf, batch_size=batch_size,
                           num_iter=num_iter, learning_rate=learning_rate,
                           clip_max_norm=clip_max_norm, seed=seed, verbose=verbose)
        self.flow_support = flow
        return None 

    def load(self, file_flow):  
        ''' load flow that estimates p( X ), given the filename of the flow. 

        args: 
            file_flow: string specifying the directory path of the flow file 

        notes: 
        - ensembling not yet implemented
        '''
        if self.flow_support is not None: 
            warnings.warn("Overwriting existing flow_support. clt+c if you don't want to do this!")
        self.flow_support = torch.load(file_flow, map_location=self.device, weights_only=False)
        return None 
    
    def load_optuna(self, study_name, study_dir, verbose=False):
        ''' load the best flow (lowest objective) of an optuna study as the
        support flow p( X ); file layout in `causalflow.study`. No ensemble.

        args: 
            study_name: str, name of optuna study

            study_dir: str, directory path where the optuna study is located
        '''
        if self.flow_support is not None: 
            warnings.warn("Overwriting existing flow_support. clt+c if you don't want to do this!")
        best = Study.best_trials(study_dir, study_name, n=1, verbose=verbose)[0]
        self.flow_support = torch.load(Study.trial_file(study_dir, study_name, best),
                                       map_location=self.device, weights_only=False)
        return None 

    def validation_loss(self, flow, X, batch_size=10000): 
        ''' mean negative log-probability of held-out covariates X under a
        trained flow (the quantity `_train` minimizes); lower is better. Use
        it as a hyper-parameter objective on an external validation set.
        '''
        X = np.atleast_2d(X)
        flow.eval()
        total = 0.
        with torch.no_grad(): 
            for i in range(0, X.shape[0], batch_size): 
                x = torch.tensor(X[i:i+batch_size].astype(np.float32)).to(self.device)
                total += -flow.log_prob(x).sum().item()
        return total / X.shape[0]

    def _train(self, X, inverse_cdf=False, batch_size=50, num_iter=300,
               learning_rate=5e-4, clip_max_norm=5, seed=0, verbose=False): 
        ''' Train a normalizing flow by providing the outcome, Y, and
        covariates, X. 

        args: 
            Y: N x D_y array specifying the outcomes. N is the number of data
                points and D_y is the dimensionality of the outcome.

            X: N x D_x array specifying the covariates N is the number of data
                points and D_x is the dimensionality of the outcome.
        
        kwargs: 

            flow: flows.Flow object that specifies the architecture of the
                flow. See `set_architecture` function within the class for
                details.  
            
            batch_size: int specifyin the training data batch size
                during training (Default: 50)

            learning_rate: float, specifying the learning rate used for
                training (Default: 5e-4) 

            clip_max_norm: float, clip gradients 

            seed: int or None, seed of the local generator for the random
                90/10 train/validation split (early stopping). The global
                numpy state is not touched. Weight initialization happens in
                `set_architecture` and is not seeded here.

            verbose: bool, If True the function will print informative messages
                during the training.

        notes:
        - X is z-scored per dimension with the mean / SD of the internal
          training rows (sbi's `standardizing_transform`, as sbi does for the
          variable a flow models), as a fixed first layer of the returned
          flow: the flow takes raw X and log p(X) is on the raw scale.
        - Sets self.train_history: dict, one value per epoch: 'training_loss'
          (mean over the epoch's training batches) and 'validation_loss'
          (internal 10%); best_valid_loss is the minimum of the latter, the
          number of epochs their length.
        '''
        X = np.atleast_2d(X)
        ndim = X.shape[1] 
        
        if inverse_cdf: raise NotImplementedError('inverse CDF transform is not yet implemented')
        # add any other checks we want to implement here. 

        # set up training/testing data
        Ntrain = int(0.9 * X.shape[0])
        if verbose: print('Ntrain= %i, Nvalid= %i' % (Ntrain, X.shape[0] - Ntrain))

        # shuffle up the data 
        ind = np.random.default_rng(seed).permutation(X.shape[0])

        data_train = X[ind][:Ntrain]
        data_valid = X[ind][Ntrain:]
        
        # set up data loaders
        train_loader = torch.utils.data.DataLoader(
                torch.tensor(data_train.astype(np.float32)).to(self.device),
                batch_size=batch_size, shuffle=True)
        valid_loader = torch.utils.data.DataLoader(
                torch.tensor(data_valid.astype(np.float32)).to(self.device),
                batch_size=batch_size, shuffle=False)

        # training the flow 
        # specify the NDE architecture
        if self._flow is None: # arbitrary architecture
            self.set_architecture(ndim, nhidden=128, nblock=5)

        # z-score X as sbi does for the variable a flow models (`standardizing_transform`, built from its
        # internal training rows): a fixed first layer (buffers, not trained), saved with the flow
        to_z = standardizing_transform(torch.tensor(data_train.astype(np.float32)))
        flow = flows.Flow(transform=transforms.CompositeTransform([to_z, self._flow._transform]),
                          distribution=self._flow._distribution)
        flow.to(self.device)

        # train flow
        optimizer = optim.Adam(flow.parameters(), lr=learning_rate)

        best_epoch, best_valid_loss, valid_losses = 0, np.inf, []
        train_losses = []
        best_flow = None
        patience = 20 

        pbar = tqdm(range(num_iter), disable=(verbose == False), desc="Epoch")

        #for epoch in range(num_iter):
        for epoch in pbar: 
            # train 
            train_loss = 0.
            for batch in train_loader: 
                optimizer.zero_grad()
                loss = -flow.log_prob(batch).mean()
                loss.backward()
                train_loss += loss.item()
                clip_grad_norm_(flow.parameters(), max_norm=clip_max_norm)
                optimizer.step()
            train_loss = train_loss/float(len(train_loader))
            train_losses.append(train_loss)
        
            # validate
            with torch.no_grad():
                valid_loss = 0.
                for batch in valid_loader: 
                    loss = -flow.log_prob(batch).mean()
                    valid_loss += loss.item()
                valid_loss = valid_loss/len(valid_loader)

                if np.isnan(valid_loss): 
                    raise ValueError("NaN in validation loss. Check the input data. Or decrease clip_max_norm")

                valid_losses.append(valid_loss)
            
            if verbose: 
                pbar.set_description('TRAINING Loss: %.2e VALIDATION Loss: %.2e' % 
                                     (train_loss, valid_loss))
                
            if valid_loss < best_valid_loss: 
                best_valid_loss = valid_loss
                best_epoch = epoch
                best_flow = copy.deepcopy(flow)
            else: 
                if epoch > best_epoch + patience: 
                    if verbose: 
                        pbar.set_description('DONE: BEST EPOCH %i BEST VALIDATION Loss: %.2e' %
                              (best_epoch, best_valid_loss))
                    break 

        self.train_history = {'training_loss': train_losses, 'validation_loss': valid_losses}
        if best_flow is None:
            raise ValueError("training failed") 
        best_flow.eval() 
        return best_flow, best_valid_loss

    def set_architecture(self, ndim, nhidden=128, nblock=5): 
        ''' make a flows.Flow object (i.e. a normalizing flow) q(X) by
        specifying the number of dimensions of X, number of hidden features,
        number of blocks. 
        
        At the moment it only supports Masked Autoregressive Flows
        (https://arxiv.org/abs/1912.02762) with a single multivariate gaussian
        as the base distribution.
        '''
        blocks = []
        for iblock in range(nblock): 
            blocks += [
                    transforms.MaskedAffineAutoregressiveTransform(
                        features=ndim, hidden_features=nhidden),
                    transforms.RandomPermutation(features=ndim)]
        transform = transforms.CompositeTransform(blocks)
    
        # single multivariate gaussian 
        base_distribution = distributions.StandardNormal(shape=[ndim])

        self._flow = flows.Flow(transform=transform, distribution=base_distribution)
        return None 
