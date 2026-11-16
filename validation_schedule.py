"""Deterministic validation sampling and a measured cumulative wall-time budget."""
import math
import numpy as np


class ValidationBudget:
    def __init__(self, config, state=None):
        self.fraction=float(config.get('max_fraction',.05))
        self.subset_samples=int(config.get('subset_samples',512))
        self.full_every=int(config.get('full_every_epochs',20))
        self.margin=float(config.get('estimate_margin',1.25))
        if not 0<self.fraction<1 or self.subset_samples<1 or self.full_every<1 or not math.isfinite(self.margin) or self.margin<1:
            raise ValueError('Invalid validation budget configuration')
        state=state or {}
        self.training_seconds=float(state.get('training_seconds',0.))
        self.validation_seconds=float(state.get('validation_seconds',0.))
        self.seconds_per_sample=state.get('seconds_per_sample')
        self.last_full_epoch=int(state.get('last_full_epoch',0))
        self.full_pending=bool(state.get('full_pending',False))
        self.best_subset_loss=float(state.get('best_subset_loss',float('inf')))

    @property
    def credit(self):
        return max(0.,self.training_seconds*self.fraction/(1-self.fraction)-self.validation_seconds)

    def estimate(self,samples):
        return None if self.seconds_per_sample is None else self.seconds_per_sample*samples*self.margin

    def plan(self,epoch,total_epochs,full_samples):
        final=epoch==total_epochs
        if epoch%self.full_every==0 or final:self.full_pending=True
        if self.credit<=0:return 'skip','wall_time_budget_exhausted'
        full_cost=self.estimate(full_samples)
        if self.full_pending:
            affordable=full_cost is not None and full_cost<=self.credit
            if final and full_cost is None:affordable=True  # bounded final calibration, never unlimited
            reserve_ok=True
            if not final and full_cost is not None:
                projected_allowance=self.training_seconds/epoch*total_epochs*self.fraction/(1-self.fraction)
                future_subset=(self.estimate(min(self.subset_samples,full_samples)) or 0.)*(total_epochs-epoch)
                reserve_ok=projected_allowance-self.validation_seconds>=2*full_cost+future_subset
            if affordable and reserve_ok:return 'full','scheduled_full_validation'
        subset_cost=self.estimate(min(self.subset_samples,full_samples))
        if subset_cost is not None and subset_cost>self.credit:return 'skip','insufficient_subset_budget'
        # Retain credit for the final full check when projected time is tight.
        if not final and full_cost is not None:
            projected_allowance=self.training_seconds/epoch*total_epochs*self.fraction/(1-self.fraction)
            if projected_allowance-self.validation_seconds<full_cost+(subset_cost or 0.):
                return 'skip','reserving_final_full_validation'
        return 'subset','full_deferred' if self.full_pending else 'fixed_subset'

    def record(self,seconds,samples,*,full_complete=False,epoch=0):
        self.validation_seconds+=max(0.,seconds)
        if samples:
            cost=seconds/samples
            # Conservative maximum, not a warm-cache assumption.
            self.seconds_per_sample=max(cost,self.seconds_per_sample or 0.)
        if full_complete:self.last_full_epoch=epoch;self.full_pending=False

    def state_dict(self):
        return dict(training_seconds=self.training_seconds,validation_seconds=self.validation_seconds,
            seconds_per_sample=self.seconds_per_sample,last_full_epoch=self.last_full_epoch,
            full_pending=self.full_pending,best_subset_loss=self.best_subset_loss)

    def summary(self):
        total=self.training_seconds+self.validation_seconds
        fraction=self.validation_seconds/total if total else 0.
        return dict(training_seconds=self.training_seconds,validation_seconds=self.validation_seconds,
            validation_fraction=fraction,target_fraction=self.fraction,remaining_seconds=self.credit,
            over_budget=fraction>self.fraction+1e-9,last_full_epoch=self.last_full_epoch,full_pending=self.full_pending)


def fixed_subset_indices(ends,count,seed):
    """Cover episodes first, then choose one seeded sample per temporal bin."""
    ends=np.asarray(ends,dtype=np.int64)
    if len(ends)==0 or np.any(np.diff(np.r_[0,ends])<=0) or count<1:raise ValueError('Invalid validation index')
    total=int(ends[-1]);count=min(int(count),total)
    if count==total:return list(range(total))
    starts=np.r_[0,ends[:-1]];lengths=ends-starts;rng=np.random.default_rng(seed)
    order=rng.permutation(len(ends));quotas=np.zeros(len(ends),dtype=np.int64)
    while int(quotas.sum())<count:
        for episode in order:
            if quotas[episode]<lengths[episode]:quotas[episode]+=1
            if int(quotas.sum())==count:break
    indices=[]
    for start,length,quota in zip(starts,lengths,quotas):
        for slot in range(int(quota)):
            lo=int(slot*length//quota);hi=int((slot+1)*length//quota)
            indices.append(int(start)+int(rng.integers(lo,hi)))
    return sorted(indices)
