"""Conservative person-to-PPE association for a fixed camera demo."""
PARTS = ('helmet', 'vest')


def associate(rows):
    people = {r['track_id']:r['xyxy'] for r in rows
              if r['class_name'].lower()=='person' and r.get('track_id') is not None}
    seen = {pid:{k:set() for k in PARTS} for pid in people}
    for row in rows:
        label = row['class_name'].lower()
        part = label.removeprefix('no_')
        if part not in PARTS or row['confidence'] < .25:
            continue
        x1,y1,x2,y2 = row['xyxy']
        cx,cy = (x1+x2)/2,(y1+y2)/2
        candidates = []
        for pid,(l,t,r,b) in people.items():
            w,h = r-l,b-t
            if w<=0 or h<=0:
                continue
            u,v = (cx-l)/w,(cy-t)/h
            low,high = (-.06,.34) if part=='helmet' else (.15,.78)
            if .03<=u<=.97 and low<=v<=high and x2-x1<=1.15*w:
                candidates.append(pid)
        state = 'missing' if label.startswith('no_') else 'present'
        for pid in candidates:
            seen[pid][part].add(state if len(candidates)==1 else 'ambiguous')
    def decide(values):
        if not values or 'ambiguous' in values:
            return 'unknown'
        return 'conflict' if len(values)>1 else next(iter(values))
    return {pid:{k:decide(values) for k,values in evidence.items()}
            for pid,evidence in seen.items()}


class AlertGate:
    """One event per sustained missing episode. Unknown cancels pending evidence."""
    def __init__(self, dwell=2., gap=.75):
        self.dwell,self.gap = dwell,gap
        self.active = {}

    def update(self,states,now):
        current,events = {},[]
        for pid,parts in states.items():
            for part,value in parts.items():
                if value!='missing':
                    continue
                key = (pid,part)
                start,last,sent = self.active.get(key,(now,now,False))
                if now-last>self.gap:
                    start,sent = now,False
                if not sent and now-start>=self.dwell:
                    events.append(dict(kind='PPE_REVIEW',track_id=pid,part=part,
                                       seconds=round(now-start,3)))
                    sent = True
                current[key] = (start,now,sent)
        self.active = current
        return events
