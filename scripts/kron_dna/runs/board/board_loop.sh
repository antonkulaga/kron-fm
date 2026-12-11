#!/bin/bash
# (3 Dec, Anton: a genomic benchmarks topic, tables updated in place with a datetime per measurement) every 10 min: for each
# label auto_panel2.sh submitted that has no row in results.tsv, once none of its jobs is queued and every shard exited 0,
# run report_one.sh, add the row with the time its last shard finished (CET), and update the standing post.
B=/data/uq2347/scratch/kron-dna/eval2080/board; P=/data/uq2347/scratch/kron-dna/eval2080/panel; VB=/data/uq2347/scratch/kron-dna/eval2080/vb
# (5 Dec, Anton 647383256: "delete and repost instead") each update posts the table anew and deletes this seat's older posts in the topic
post() { python3 $B/render.py > $B/post.md && (K=$(ls -d /home/uq2347/.claude/plugins/cache/agent-seat-blueprints/seats/0.1.* | grep -v tmp | sort -V | tail -1); cd /data/uq2347/sources/kron-fm-dna && sh $K/bin/py.sh $K/classes/base/watchdog.py keep dna-trainer --forget genomic-benchmarks && sh $K/bin/py.sh $K/classes/base/watchdog.py keep dna-trainer genomic-benchmarks '#kron-fm>genomic benchmarks' $B/post.md --prune) >> $B/board.log 2>&1; }
# (5 Dec, Anton 647382414: an in-place edit sends no notice) after each update, one line to the topic naming what was added
note() { local names; names=$(python3 -c "
import re,sys
src=open('$B/render.py').read(); i=src.index('NAME = {'); j=src.index('}', i)+1; NAME=eval(src[i+7:j])
out=[]
for l in sys.argv[1:]:
    m=re.match(r'(.+)-(\\d+)k$', l); out.append(f'{NAME.get(m.group(1), m.group(1))} at {m.group(2)}k' if m else l)
print('; '.join(out))" $*); (K=$(ls -d /home/uq2347/.claude/plugins/cache/agent-seat-blueprints/seats/0.1.* | grep -v tmp | sort -V | tail -1); cd /data/uq2347/sources/kron-fm-dna && sh $K/bin/py.sh $K/classes/base/watchdog.py send dna-trainer '#kron-fm>genomic benchmarks' "info: the table above is updated: $names (new species). Full numbers in the standing post.") >> $B/board.log 2>&1; }
while true; do
  changed=0; added=""
  for L in $(cat $P/auto_panel.done); do
    cut -f1 $B/results.tsv | grep -qx "$L" && continue
    squeue -u uq2347 -h -o '%j' | grep -qE -- "-$L(-s[0-9]+)?$" && continue
    n=$(ls $VB/{asb,har,vexseq,eqtl}-$L/shard-[0-9]*.log 2>/dev/null | grep -v try1 | wc -l); [ "$n" -ge 24 ] || continue
    bad=0; for f in $(ls $VB/{asb,har,vexseq,eqtl}-$L/shard-[0-9]*.log | grep -v try1); do tail -c 3000 $f | grep -qE 'Error|Traceback' && bad=1; done
    if [ $bad = 1 ]; then grep -qx "$L" $B/failed.txt 2>/dev/null || { echo "$L" >> $B/failed.txt; echo "$(date +%F' '%T) $L has a failed shard; not recorded" >> $B/board.log; }; continue; fi
    line=$(bash $P/report_one.sh $L 2>/dev/null | tail -1)
    set -- $(echo "$line" | sed -E 's/(VEX|MFASS) +\|/\1 - |/g' | tr -d '|' | sed -E 's/ (binding|HAR|VEX|MFASS|EQTL) / /g')   # (8 Dec) MFASS column, empty values as -
    [ $# -eq 9 ] || { echo "$(date +%F' '%T) $L report incomplete: $line" >> $B/board.log; continue; }
    t=$(ls -t $VB/{asb,har,vexseq,eqtl}-$L/shard-*.log | head -1 | xargs stat -c %Y); t=$(TZ=Europe/Berlin date -d @$t '+%Y-%m-%d %H:%M')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$t" "$2" "$3" "$4" "$5" "$6" "$8" "$7" >> $B/results.tsv
    echo "$(date +%F' '%T) recorded $line" >> $B/board.log; changed=1; added="$added $L"
  done
  g=$(python3 $B/genes_collect.py 2>> $B/board.log); [ -n "$g" ] && { changed=1; added="$added $g"; echo "$(date +%F' '%T) genes recorded: $g" >> $B/board.log; }   # (5 Dec) gene scores per checkpoint
  [ $changed = 1 ] && post   # a fresh post notifies by itself (note() kept unused)
  # (11 Dec, Anton 649256540: the table must stay the last message in the topic) when anything was posted below it, post it anew
  if [ $changed = 0 ]; then
    tid=$(grep -oP 'genomic-benchmarks posted to .*:\K[0-9]+$' $B/board.log | tail -1)
    nid=$(cd /data/uq2347/sources/kron-fm-dna && sh $(ls -d /home/uq2347/.claude/plugins/cache/agent-seat-blueprints/seats/0.1.* | grep -v tmp | sort -V | tail -1)/bin/py.sh $B/newest.py 2>>$B/board.log | awk '{print $2}')
    [ -n "$tid" ] && [ -n "$nid" ] && [ "$nid" != "$tid" ] && { echo "$(date +%F' '%T) table not last ($nid after $tid): posting anew" >> $B/board.log; post; }
  fi
  sleep 600
done
