#!/bin/bash
# Pack what a rented machine needs for the full-library runs into one tar file: this repository's working tree (tracked
# files and new ones that are not ignored), the reset-sampling tree (runs/sampler/code: supermimic ed8f2d4 with
# runs/sampler/supermimic.patch), RLAlg (../RLAlg, which supermimic imports), and one robot's train and test libraries.
#   ./runs/full/pack.sh [29dof|23dof] [out.tar]        default: 29dof, data/trustmimic_<dof>.tar (data/ is not tracked)
#   SET=lafan ./runs/full/pack.sh 29dof               another motion set: data/motions/<set>_<dof>.npz in place of the libraries
# On the machine:
#   tar -xf trustmimic_29dof.tar && cd trustmimic
#   python3.12 -m venv ~/fbenv && ~/fbenv/bin/pip install -r requirements.txt
#   export PY=~/fbenv/bin/python
#   TRAIN_ONLY=1 ./runs/full/launch.sh "0 1" qs base qs:1 base:1 xs:0:15000 q:0:15000 s:0:15000 qs:2 base:2
# The robot model is downloaded by newton on first use, so the machine needs the network once. The benchmarks run on
# the machine the bundle came from, on checkpoints fetched as training goes: ./runs/full/follow.sh user@host:trustmimic
set -e
dof=${1:-29dof}; out=${2:-data/trustmimic_$dof${SET:+_$SET}.tar}
libs="bones_seed_train_$dof.npz bones_seed_test_$dof.npz bones_seed_split.json"; [ -z "$SET" ] || libs=${SET}_$dof.npz
here=$(basename $PWD)
for f in $(for l in $libs; do echo data/motions/$l; done) runs/sampler/code/supermimic ../RLAlg/RLAlg; do
  [ -e $f ] || { echo "missing $f"; exit 1; }
done
list=$(mktemp); trap 'rm -f $list' EXIT
git ls-files -co --exclude-standard | grep -v '^data/' | sed "s#^#$here/#" > $list
(cd .. && find $here/runs/sampler/code/supermimic $here/runs/sampler/code/scripts $here/runs/sampler/code/tests $here/runs/sampler/code/pyproject.toml \
   -type f ! -name '*.pyc' ! -path '*/__pycache__/*') >> $list
for f in $libs; do echo $here/data/motions/$f >> $list; done
mkdir -p $(dirname $out)
tar -cf $out -C .. -T $list
# RLAlg goes in under deps/, where run.sh looks for it
tar -rf $out -C .. --transform "s#^RLAlg#$here/deps/RLAlg#" $(cd .. && git -C RLAlg ls-files | grep '^RLAlg/' | sed 's#^#RLAlg/#')
echo "wrote $out: $(du -h $out | cut -f1), $(tar -tf $out | wc -l) files"
echo "supermimic tree: ed8f2d4 + patch; trustmimic: $(git rev-parse --short HEAD)$(git status --short | grep -q . && echo ' + uncommitted changes'); RLAlg: $(git -C ../RLAlg rev-parse --short HEAD)"
