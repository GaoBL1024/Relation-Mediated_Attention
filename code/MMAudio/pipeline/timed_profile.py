"""Rank-zero wall-clock phases and time-window throughput reporting."""
import math
import statistics


class TimedProfile:
    def __init__(self,warmup_steps=200,settle_seconds=60,duration_seconds=600):
        if warmup_steps<0 or settle_seconds<0 or duration_seconds<=0:raise ValueError('Invalid profiling budget')
        self.warmup_steps=warmup_steps;self.settle_seconds=settle_seconds;self.duration_seconds=duration_seconds
        self.settle_start=None;self.start=None;self.phase=0

    def update(self,steps,now):
        if self.phase==2:return 2
        if steps<self.warmup_steps:return 0
        if self.settle_start is None:self.settle_start=now
        if self.start is None and now-self.settle_start>=self.settle_seconds:
            self.start=now;self.phase=1
        if self.start is not None and now-self.start>=self.duration_seconds:self.phase=2
        return self.phase


def window_report(offsets,elapsed,batch_size):
    windows=[]
    for i in range(math.ceil(elapsed/60)):
        start=i*60;end=min((i+1)*60,elapsed)
        steps=sum(start<t<=end for t in offsets)
        windows.append({'start_s':start,'end_s':end,'steps':steps,'samples_per_second':steps*batch_size/(end-start)})
    full=[w['samples_per_second'] for w in windows if w['end_s']-w['start_s']>=59.9]
    drift=(full[-1]/full[0]-1)*100 if len(full)>=2 and full[0]>0 else None
    cv=statistics.pstdev(full)/statistics.mean(full)*100 if len(full)>=2 and statistics.mean(full)>0 else None
    return {'minute_windows':windows,'first_to_last_full_minute_change_percent':drift,
            'full_minute_throughput_cv_percent':cv,
            'stability_screen':'PASS' if drift is not None and abs(drift)<=10 and cv<=10 else 'REVIEW',
            'stability_criterion':'absolute first/last full-minute drift <=10% and full-minute throughput CV <=10%; screening only'}
