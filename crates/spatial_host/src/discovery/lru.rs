//! A small cache bounded by entry count and total weight.
use std::collections::HashMap;

struct Entry<V> {
    value: V,
    weight: usize,
    used: u64,
}
pub(super) struct Lru<K, V> {
    entries: HashMap<K, Entry<V>>,
    clock: u64,
    weight: usize,
    max_entries: usize,
    max_weight: usize,
}
impl<K: std::hash::Hash + Eq + Clone, V: Clone> Lru<K, V> {
    pub fn new(max_entries: usize, max_weight: usize) -> Self {
        Self {
            entries: HashMap::new(),
            clock: 0,
            weight: 0,
            max_entries,
            max_weight,
        }
    }
    pub fn get(&mut self, key: &K) -> Option<V> {
        self.clock += 1;
        let entry = self.entries.get_mut(key)?;
        entry.used = self.clock;
        Some(entry.value.clone())
    }
    pub fn insert(&mut self, key: K, value: V, weight: usize) {
        self.clock += 1;
        let entry = Entry {
            value,
            weight,
            used: self.clock,
        };
        self.weight += weight;
        if let Some(old) = self.entries.insert(key, entry) {
            self.weight -= old.weight;
        }
        while self.entries.len() > self.max_entries || self.weight > self.max_weight {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.used)
                .map(|(key, _)| key.clone())
                .expect("an over-full cache has entries");
            self.remove(&oldest);
        }
    }
    pub fn remove(&mut self, key: &K) {
        if let Some(old) = self.entries.remove(key) {
            self.weight -= old.weight;
        }
    }
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

#[test]
fn discovery_cache_evicts_least_recently_used_by_count_and_weight() {
    let mut cache = Lru::new(3, 100);
    for key in ["a", "b", "c"] {
        cache.insert(key, key, 10);
    }
    assert_eq!(cache.get(&"a"), Some("a"));
    cache.insert("d", "d", 10);
    assert_eq!(cache.get(&"b"), None);
    assert_eq!(cache.get(&"a"), Some("a"));
    cache.insert("heavy", "heavy", 90);
    assert_eq!((cache.len(), cache.weight), (2, 100));
    assert_eq!(cache.get(&"a"), Some("a"));
    cache.insert("a", "again", 5);
    assert_eq!((cache.len(), cache.weight), (2, 95));
    cache.insert("impossible", "impossible", 101);
    assert_eq!((cache.len(), cache.weight), (0, 0));
}
