pub mod error;

use {
    crate::error::{
        MolluskError::{
            Custom, ElfAccountNotFound, ProgramAccountNotFound, SimulateTransactionError,
        },
        Result,
    },
    mollusk_svm::Mollusk as MolluskSvm,
    mollusk_svm_result::types::{InstructionResult, ProgramResult},
    solana_account::Account,
    solana_bincode::limited_deserialize,
    solana_loader_v3_interface::state::UpgradeableLoaderState::{self, *},
    solana_program::{
        clock::Clock, instruction::Instruction, pubkey::Pubkey, rent::Rent, sysvar::Sysvar,
    },
    solana_sdk_ids::{bpf_loader, bpf_loader_deprecated, bpf_loader_upgradeable, native_loader},
    solana_svm_log_collector::LogCollector,
    solana_system_interface::program as system_program,
    std::{
        cell::RefCell,
        collections::{HashMap, HashSet},
        iter::once,
        ops::{Deref, DerefMut},
        rc::Rc,
    },
};

pub const MOLLUSK_BUILTIN: [Pubkey; 1] = [system_program::ID];

/// Pick the Clock the SBF program observes: `Some(c)` pins the caller-supplied
/// clock (rome-sdk sizes a SENT leg at the next-block clock); `None` resolves
/// `Clock::get()`. Extracted so the selection is unit-testable without sysvar stubs.
fn resolve_clock(clock: Option<Clock>) -> Result<Clock> {
    match clock {
        Some(c) => Ok(c),
        None => Ok(Clock::get()?),
    }
}

/// The rent the engines carry. Production reads the process-wide stub the Rome
/// emulator refreshes from the chain on every emulation; unit tests have no stubs,
/// so they set it per thread.
#[cfg(not(test))]
fn current_rent() -> Result<Rent> {
    Ok(Rent::get()?)
}

#[cfg(test)]
thread_local! {
    static TEST_RENT: RefCell<Option<Rent>> = RefCell::new(Some(Rent::default()));
    /// The epoch of the stub clock; `None` means it equals the call's epoch.
    static TEST_STUB_EPOCH: RefCell<Option<u64>> = const { RefCell::new(None) };
    /// Number of stub reads (rent and clock), to pin that a same-epoch call makes none.
    static TEST_STUB_READS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn current_rent() -> Result<Rent> {
    TEST_STUB_READS.with(|n| n.set(n.get() + 1));
    TEST_RENT
        .with(|r| r.borrow().clone())
        .ok_or_else(|| Custom("rent unavailable".into()))
}

fn build_svm(rent: Rent) -> MolluskSvm {
    let mut mollusk = MolluskSvm::default();
    mollusk.compute_budget.heap_size = 256 * 1024;
    mollusk.compute_budget.compute_unit_limit = u64::MAX / 1000;
    mollusk.sysvars.rent = rent;
    mollusk
}

/// The SVM a worker thread starts with. Production: `Mollusk::svm()`. Unit tests have
/// no sysvar stubs, so they build the same SVM from the per-thread test rent.
fn new_thread_svm() -> MolluskSvm {
    #[cfg(not(test))]
    {
        Mollusk::svm()
    }
    #[cfg(test)]
    {
        build_svm(current_rent().expect("test rent"))
    }
}

/// The epoch of the Clock the sysvar registry serves (`Clock::get()`).
#[cfg(not(test))]
fn stub_epoch(_call_epoch: u64) -> Result<u64> {
    Ok(Clock::get()?.epoch)
}

#[cfg(test)]
fn stub_epoch(call_epoch: u64) -> Result<u64> {
    TEST_STUB_READS.with(|n| n.set(n.get() + 1));
    Ok(TEST_STUB_EPOCH.with(|e| e.borrow().unwrap_or(call_epoch)))
}

/// Solana changes rent and built-in programs only at an epoch boundary, so nothing is
/// refreshed inside an epoch: a call at or below the recorded epoch is one comparison.
/// When the call's epoch is higher (or none is recorded), the engine takes the registry
/// rent, and with `drop_programs` it is rebuilt with an empty program cache (not on the
/// first call). The registry is process-wide and installed per emulation, so it can
/// still hold an older fetch: the epoch is recorded only when the registry's own clock
/// is at the call's epoch, else the next call refreshes again. The clock is read before
/// the rent because the emulator installs the clock first. A failed read is an error
/// and records nothing.
fn refresh_on_epoch(
    svm: &mut MolluskSvm,
    seen: &mut Option<u64>,
    epoch: u64,
    drop_programs: bool,
) -> Result<()> {
    if matches!(*seen, Some(last) if epoch <= last) {
        return Ok(());
    }
    let matches_stub = stub_epoch(epoch)? == epoch;
    let rent = current_rent()?;
    if drop_programs && seen.is_some() {
        *svm = build_svm(rent);
    } else if svm.sysvars.rent != rent {
        svm.sysvars.rent = rent;
    }
    if matches_stub {
        *seen = Some(epoch);
    }
    Ok(())
}

thread_local! {
    /// Used by `execute_with_sysvar` / `execute_with_sysvar_at` only. Rebuilt at an epoch
    /// change.
    static CACHED_SVM: RefCell<MolluskSvm> = RefCell::new(new_thread_svm());
    /// Used by `execute_with_sysvar_at_cu_limit` only: its own SVM and program cache,
    /// so the other execute methods never see what this path loads or reloads.
    static PRE_IX_SVM: RefCell<MolluskSvm> = RefCell::new(new_thread_svm());
    /// The epoch each engine last refreshed for (see `refresh_on_epoch`).
    static CACHED_EPOCH: RefCell<Option<u64>> = const { RefCell::new(None) };
    static PRE_IX_EPOCH: RefCell<Option<u64>> = const { RefCell::new(None) };
    /// Code identity of each program as loaded into `PRE_IX_SVM` (and nowhere else).
    static PRE_IX_PROGRAM_KEYS: RefCell<HashMap<Pubkey, ProgramKey>> = RefCell::new(HashMap::new());
}

/// Cheap identity of a program's code, read from account headers only (the ELF is
/// never hashed or copied to compute it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProgramKey {
    /// Loader v1/v2 program or an upgradeable-loader buffer: the data length.
    Direct { len: usize },
    /// Upgradeable program: its ProgramData address and the slot of the last
    /// deploy (every upgrade changes the slot).
    Upgradeable { programdata: Pubkey, slot: u64 },
}

/// Sets the SVM compute-unit limit for one call and restores the previous value
/// when dropped, also when the call panics (the SVM is thread-local and shared, and
/// the caller catches panics).
struct CuLimitGuard<'a> {
    svm: &'a mut MolluskSvm,
    previous: u64,
}

impl<'a> CuLimitGuard<'a> {
    fn new(svm: &'a mut MolluskSvm, limit: u64) -> Self {
        let previous = svm.compute_budget.compute_unit_limit;
        svm.compute_budget.compute_unit_limit = limit;
        Self { svm, previous }
    }
}

impl Deref for CuLimitGuard<'_> {
    type Target = MolluskSvm;
    fn deref(&self) -> &MolluskSvm {
        self.svm
    }
}

impl DerefMut for CuLimitGuard<'_> {
    fn deref_mut(&mut self) -> &mut MolluskSvm {
        self.svm
    }
}

impl Drop for CuLimitGuard<'_> {
    fn drop(&mut self) {
        self.svm.compute_budget.compute_unit_limit = self.previous;
    }
}

pub struct Mollusk<'a> {
    pub store: HashMap<Pubkey, Account>,
    pub upgradeable_elf: &'a HashMap<Pubkey, Account>,
}

impl<'a> Mollusk<'a> {
    pub fn svm() -> MolluskSvm {
        build_svm(Rent::get().expect("rent expected"))
    }
    pub fn new(
        store: HashMap<Pubkey, Account>,
        upgradeable_elf: &'a HashMap<Pubkey, Account>,
    ) -> Result<Self> {
        Ok(Self {
            store,
            upgradeable_elf,
        })
    }
    pub fn exec_keys(&self, ix: &Instruction) -> Result<HashSet<Pubkey>> {
        let mut set = HashSet::new();

        for meta in ix.accounts.iter() {
            let acc = self
                .store
                .get(&meta.pubkey)
                .ok_or(SimulateTransactionError(format!(
                    "expected account {}",
                    meta.pubkey
                )))?;

            if acc.executable {
                set.insert(meta.pubkey);
            }
        }
        set.insert(ix.program_id);

        Ok(set)
    }
    fn load_elf(&self, program: &Pubkey) -> Result<Vec<u8>> {
        let acc = &self
            .store
            .get(program)
            .ok_or(ProgramAccountNotFound(*program))?;

        if acc.owner == bpf_loader::id() || acc.owner == bpf_loader_deprecated::id() {
            return Ok(acc.data.clone());
        }

        if acc.owner != bpf_loader_upgradeable::id() {
            return Err(Custom(format!("{program} is not SBF program")));
        }

        match limited_deserialize(&acc.data, u64::MAX)? {
            Program {
                programdata_address: key,
            } => self.load_upgradeable_elf(&key),
            Buffer { .. } => {
                let offset = UpgradeableLoaderState::size_of_buffer_metadata();
                Ok(acc.data[offset..].to_vec())
            }
            _ => Err(Custom(format!(
                "{program} is not an upgradeable loader buffer or program account"
            ))),
        }
    }
    fn load_upgradeable_elf(&self, program: &Pubkey) -> Result<Vec<u8>> {
        let acc = self
            .upgradeable_elf
            .get(program)
            .ok_or(ElfAccountNotFound(*program))?;

        match limited_deserialize(&acc.data, u64::MAX)? {
            ProgramData { .. } => {
                let offset = UpgradeableLoaderState::size_of_programdata_metadata();
                Ok(acc.data[offset..].to_vec())
            }
            _ => Err(Custom(format!("Program {program} has been closed"))),
        }
    }
    pub fn execute_with_sysvar(
        &self,
        ix: &Instruction,
        logger: Option<Rc<RefCell<LogCollector>>>,
    ) -> Result<InstructionResult> {
        self.execute_with_sysvar_at(ix, logger, None)
    }

    /// Like `execute_with_sysvar`, but pins the Clock the SBF program observes:
    /// `Some(clock)` sets `svm.sysvars.clock` directly; `None` keeps the original
    /// `Clock::get()` behavior. Additive — `execute_with_sysvar` delegates with `None`.
    pub fn execute_with_sysvar_at(
        &self,
        ix: &Instruction,
        logger: Option<Rc<RefCell<LogCollector>>>,
        clock: Option<Clock>,
    ) -> Result<InstructionResult> {
        let accounts = ix
            .accounts
            .iter()
            .map(|a| a.pubkey)
            .chain(once(ix.program_id))
            .map(|pubkey| {
                let account = self
                    .store
                    .get(&pubkey)
                    .ok_or_else(|| SimulateTransactionError(format!("expected account {pubkey}")))?
                    .clone();
                Ok((pubkey, account))
            })
            .collect::<Result<HashMap<Pubkey, Account>>>()?
            .into_iter()
            .collect::<Vec<_>>();

        let keys = self.exec_keys(ix)?;

        CACHED_SVM.with(|cell| -> Result<InstructionResult> {
            let mut svm = cell.borrow_mut();
            let clock = resolve_clock(clock)?;
            CACHED_EPOCH.with(|seen| {
                refresh_on_epoch(&mut svm, &mut seen.borrow_mut(), clock.epoch, true)
            })?;
            svm.logger = logger;
            svm.sysvars.clock = clock;

            for program in keys {
                if Mollusk::builtin(&program) {
                    continue;
                }
                let cached = svm.program_cache.load_program(&program).is_some();
                if !cached {
                    let elf = self.load_elf(&program)?;
                    svm.add_program_with_loader_and_elf(
                        &program,
                        &bpf_loader_upgradeable::id(),
                        &elf,
                    );
                }
            }
            Ok(svm.process_instruction(ix, &accounts))
        })
    }
    /// Cheap code identity of `program`, from the program and ProgramData headers.
    fn program_key(&self, program: &Pubkey) -> Result<ProgramKey> {
        let acc = self
            .store
            .get(program)
            .ok_or(ProgramAccountNotFound(*program))?;

        if acc.owner == bpf_loader::id() || acc.owner == bpf_loader_deprecated::id() {
            return Ok(ProgramKey::Direct {
                len: acc.data.len(),
            });
        }

        if acc.owner != bpf_loader_upgradeable::id() {
            return Err(Custom(format!("{program} is not SBF program")));
        }

        match limited_deserialize::<UpgradeableLoaderState>(&acc.data, u64::MAX)? {
            Program {
                programdata_address,
            } => {
                let data_acc = self
                    .upgradeable_elf
                    .get(&programdata_address)
                    .ok_or(ElfAccountNotFound(programdata_address))?;
                match limited_deserialize::<UpgradeableLoaderState>(&data_acc.data, u64::MAX)? {
                    ProgramData { slot, .. } => Ok(ProgramKey::Upgradeable {
                        programdata: programdata_address,
                        slot,
                    }),
                    _ => Err(Custom(format!(
                        "Program {programdata_address} has been closed"
                    ))),
                }
            }
            Buffer { .. } => Ok(ProgramKey::Direct {
                len: acc.data.len(),
            }),
            _ => Err(Custom(format!(
                "{program} is not an upgradeable loader buffer or program account"
            ))),
        }
    }

    /// For the pre-instruction path only. Like `execute_with_sysvar_at`, with two
    /// differences:
    ///
    /// * the SVM compute-unit limit is `cu_limit` for this call and is restored to
    ///   its previous value afterwards, also after a panic, so the other execute
    ///   methods keep their own (effectively unbounded) budget;
    /// * a cached program is reloaded when its code changed (the ProgramData deploy
    ///   slot for upgradeable programs, the data length for loader v1/v2 programs
    ///   and buffers). A loader-owned program whose key cannot be read (ProgramData
    ///   closed or missing) is an error, not a cached run; only native-loader
    ///   entries that are already cached are skipped.
    ///
    /// Its rent is refreshed at an epoch change (`refresh_on_epoch`); it keeps its
    /// programs across it, and they reload by their own key.
    ///
    /// It runs on its own thread-local SVM (`PRE_IX_SVM`), so it never reads or
    /// writes the program cache of `execute_with_sysvar` / `execute_with_sysvar_at`,
    /// which are unchanged and keep their own cache and budget.
    pub fn execute_with_sysvar_at_cu_limit(
        &self,
        ix: &Instruction,
        logger: Option<Rc<RefCell<LogCollector>>>,
        clock: Option<Clock>,
        cu_limit: u64,
    ) -> Result<InstructionResult> {
        PRE_IX_SVM.with(|cell| {
            let mut svm = cell.borrow_mut();
            PRE_IX_PROGRAM_KEYS.with(|keys| {
                PRE_IX_EPOCH.with(|seen| {
                    self.execute_pre_ix_on(
                        &mut svm,
                        &mut keys.borrow_mut(),
                        &mut seen.borrow_mut(),
                        ix,
                        logger,
                        clock,
                        cu_limit,
                    )
                })
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_pre_ix_on(
        &self,
        svm: &mut MolluskSvm,
        loaded: &mut HashMap<Pubkey, ProgramKey>,
        epoch: &mut Option<u64>,
        ix: &Instruction,
        logger: Option<Rc<RefCell<LogCollector>>>,
        clock: Option<Clock>,
        cu_limit: u64,
    ) -> Result<InstructionResult> {
        let accounts = ix
            .accounts
            .iter()
            .map(|a| a.pubkey)
            .chain(once(ix.program_id))
            .map(|pubkey| {
                let account = self
                    .store
                    .get(&pubkey)
                    .ok_or_else(|| SimulateTransactionError(format!("expected account {pubkey}")))?
                    .clone();
                Ok((pubkey, account))
            })
            .collect::<Result<HashMap<Pubkey, Account>>>()?
            .into_iter()
            .collect::<Vec<_>>();

        let keys = self.exec_keys(ix)?;

        let clock = resolve_clock(clock)?;
        refresh_on_epoch(svm, epoch, clock.epoch, false)?;
        let mut svm = CuLimitGuard::new(svm, cu_limit);
        svm.logger = logger;
        svm.sysvars.clock = clock;

        for program in keys {
            if Mollusk::builtin(&program) {
                continue;
            }
            let cached = svm.program_cache.load_program(&program).is_some();
            // Native-loader entries (builtins the SVM already carries) have no ELF.
            if cached
                && self
                    .store
                    .get(&program)
                    .is_some_and(|acc| acc.owner == native_loader::id())
            {
                continue;
            }
            // Any other program needs a readable key: a closed or missing ProgramData
            // is an error here, as it is on chain, never a run of the cached code.
            let key = self.program_key(&program)?;
            if !cached || loaded.get(&program) != Some(&key) {
                let elf = self.load_elf(&program)?;
                svm.add_program_with_loader_and_elf(&program, &bpf_loader_upgradeable::id(), &elf);
                loaded.insert(program, key);
            }
        }
        Ok(svm.process_instruction(ix, &accounts))
    }
    pub fn builtin(key: &Pubkey) -> bool {
        MOLLUSK_BUILTIN.contains(key)
    }
    pub fn is_success(res: &InstructionResult) -> bool {
        matches!(res.program_result, ProgramResult::Success)
    }
}

#[cfg(test)]
mod clock_inject_tests {
    use super::*;

    // `Some` returns the injected clock verbatim without calling `Clock::get()`,
    // so it holds with no sysvar stubs installed.
    #[test]
    fn some_injects_the_supplied_clock() {
        let c = Clock {
            unix_timestamp: 1_777_000_123,
            slot: 42,
            ..Default::default()
        };

        let got = resolve_clock(Some(c.clone())).expect("Some path must not error");
        assert_eq!(got.unix_timestamp, c.unix_timestamp);
        assert_eq!(got.slot, c.slot);
    }

    // `None` routes through `Clock::get()`, which fails closed with no stubs
    // installed — so an Err here proves the fallback path, not an injected value.
    // (E2E "SBF reads the injected clock" is the live same-second race gate.)
    #[test]
    fn none_falls_back_to_clock_get() {
        assert!(
            resolve_clock(None).is_err(),
            "None path must call Clock::get(), which errors with no stubs installed"
        );
    }
}

#[cfg(test)]
mod account_store_tests {
    use super::*;
    use solana_program::instruction::AccountMeta;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn missing_instruction_account_is_reported_not_panicked() {
        let present = Pubkey::new_unique();
        let missing = Pubkey::new_unique();
        let ix = Instruction {
            program_id: system_program::ID,
            accounts: vec![
                AccountMeta::new_readonly(present, false),
                AccountMeta::new_readonly(missing, false),
            ],
            data: vec![],
        };
        let mut store = HashMap::new();
        store.insert(present, Account::default());
        store.insert(system_program::ID, Account::default());
        let elfs = HashMap::new();
        let mollusk = Mollusk::new(store, &elfs).expect("construct mollusk");

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            mollusk.execute_with_sysvar_at(&ix, None, Some(Clock::default()))
        }));

        let result = outcome.expect("missing account must not panic");
        let error = result.expect_err("missing account must fail composition");
        assert!(
            error.to_string().contains(&missing.to_string()),
            "error must identify the missing account: {error}"
        );
    }
}

#[cfg(test)]
mod pre_ix_cu_limit_tests {
    use super::*;
    use solana_program::instruction::InstructionError;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    // Hand-assembled SBPF v3 programs (from agave's bpf-loader test ELFs): the first
    // returns 0 (`mov r0, 0; exit`), the second returns an error.
    const OK_ELF: &[u8] = include_bytes!("../tests/fixtures/sbpfv3_return_ok.so");
    const ERR_ELF: &[u8] = include_bytes!("../tests/fixtures/sbpfv3_return_err.so");

    // The limit the SVM carries between calls (stands in for the unbounded default).
    const AMBIENT_LIMIT: u64 = 777_777;

    fn svm() -> MolluskSvm {
        let mut svm = MolluskSvm::default();
        svm.compute_budget.compute_unit_limit = AMBIENT_LIMIT;
        svm
    }

    /// `ok_elf` with its `mov r0, 0` replaced by `ja -1`: an endless loop.
    fn loop_elf() -> Vec<u8> {
        let mut elf = OK_ELF.to_vec();
        let mov = [0xb7u8, 0, 0, 0, 0, 0, 0, 0];
        let at = elf
            .windows(8)
            .position(|w| w == mov)
            .expect("mov r0, 0 in the fixture");
        elf[at..at + 8].copy_from_slice(&[0x05, 0, 0xff, 0xff, 0, 0, 0, 0]);
        elf
    }

    fn loader_v2_account(elf: &[u8]) -> Account {
        Account {
            lamports: 1,
            data: elf.to_vec(),
            owner: bpf_loader::id(),
            executable: true,
            rent_epoch: 0,
        }
    }

    fn call(program: Pubkey) -> Instruction {
        Instruction {
            program_id: program,
            accounts: vec![],
            data: vec![],
        }
    }

    /// An upgradeable-loader program account and its ProgramData account.
    fn upgradeable(programdata: Pubkey, slot: u64, elf: &[u8]) -> (Account, Account) {
        let program_acc = Account {
            lamports: 1,
            data: bincode::serialize(&UpgradeableLoaderState::Program {
                programdata_address: programdata,
            })
            .unwrap(),
            owner: bpf_loader_upgradeable::id(),
            executable: true,
            rent_epoch: 0,
        };
        let mut data = bincode::serialize(&UpgradeableLoaderState::ProgramData {
            slot,
            upgrade_authority_address: Some(Pubkey::new_unique()),
        })
        .unwrap();
        assert_eq!(
            data.len(),
            UpgradeableLoaderState::size_of_programdata_metadata()
        );
        data.extend_from_slice(elf);
        let data_acc = Account {
            lamports: 1,
            data,
            owner: bpf_loader_upgradeable::id(),
            executable: false,
            rent_epoch: 0,
        };
        (program_acc, data_acc)
    }

    fn run(
        store: &HashMap<Pubkey, Account>,
        elfs: &HashMap<Pubkey, Account>,
        svm: &mut MolluskSvm,
        loaded: &mut HashMap<Pubkey, ProgramKey>,
        program: Pubkey,
        cu_limit: u64,
    ) -> Result<InstructionResult> {
        Mollusk::new(store.clone(), elfs)
            .expect("construct mollusk")
            .execute_pre_ix_on(
                svm,
                loaded,
                &mut None,
                &call(program),
                None,
                Some(Clock::default()),
                cu_limit,
            )
    }

    #[test]
    fn cu_limit_is_enforced_and_restored() {
        let looping = Pubkey::new_unique();
        let fine = Pubkey::new_unique();
        let mut store = HashMap::new();
        store.insert(looping, loader_v2_account(&loop_elf()));
        store.insert(fine, loader_v2_account(OK_ELF));
        let elfs = HashMap::new();
        let mut svm = svm();
        let mut loaded = HashMap::new();

        let res = run(&store, &elfs, &mut svm, &mut loaded, looping, 1_000).expect("executes");
        // The SBF VM reports an exhausted meter as ProgramFailedToComplete.
        assert_eq!(
            res.raw_result,
            Err(InstructionError::ProgramFailedToComplete)
        );
        assert_eq!(res.compute_units_consumed, 1_000);
        assert_eq!(svm.compute_budget.compute_unit_limit, AMBIENT_LIMIT);

        let res = run(&store, &elfs, &mut svm, &mut loaded, fine, 1_000_000).expect("executes");
        assert!(Mollusk::is_success(&res), "{:?}", res.raw_result);
        assert_eq!(svm.compute_budget.compute_unit_limit, AMBIENT_LIMIT);
    }

    #[test]
    fn cu_limit_is_restored_after_a_panic() {
        let broken = Pubkey::new_unique();
        let fine = Pubkey::new_unique();
        let mut store = HashMap::new();
        // Not an ELF: loading it panics inside the SVM program cache.
        store.insert(broken, loader_v2_account(&[1, 2, 3, 4]));
        store.insert(fine, loader_v2_account(OK_ELF));
        let elfs = HashMap::new();
        let mut svm = svm();
        let mut loaded = HashMap::new();

        let outcome = catch_unwind(AssertUnwindSafe(|| {
            run(&store, &elfs, &mut svm, &mut loaded, broken, 5_000)
        }));
        assert!(outcome.is_err(), "loading a broken ELF must panic");
        assert_eq!(svm.compute_budget.compute_unit_limit, AMBIENT_LIMIT);

        // The SVM is still usable and the next call gets its own limit.
        let res = run(&store, &elfs, &mut svm, &mut loaded, fine, 1_000_000).expect("executes");
        assert!(Mollusk::is_success(&res));
        assert_eq!(svm.compute_budget.compute_unit_limit, AMBIENT_LIMIT);
    }

    #[test]
    fn guard_restores_the_previous_limit_on_drop() {
        let mut svm = svm();
        {
            let mut guard = CuLimitGuard::new(&mut svm, 42);
            assert_eq!(guard.compute_budget.compute_unit_limit, 42);
            guard.compute_budget.compute_unit_limit = 43;
        }
        assert_eq!(svm.compute_budget.compute_unit_limit, AMBIENT_LIMIT);
    }

    #[test]
    fn upgradeable_program_reloads_only_when_the_deploy_slot_changes() {
        let program = Pubkey::new_unique();
        let mut svm = svm();
        let mut loaded = HashMap::new();
        let programdata = Pubkey::new_unique();
        let step = |slot: u64,
                    elf: &[u8],
                    svm: &mut MolluskSvm,
                    loaded: &mut HashMap<Pubkey, ProgramKey>| {
            let (program_acc, data_acc) = upgradeable(programdata, slot, elf);
            let mut store = HashMap::new();
            store.insert(program, program_acc);
            let mut elfs = HashMap::new();
            elfs.insert(programdata, data_acc);
            run(&store, &elfs, svm, loaded, program, 1_000_000).expect("executes")
        };

        // First call loads slot 1 (the OK program).
        let res = step(1, OK_ELF, &mut svm, &mut loaded);
        assert!(Mollusk::is_success(&res));
        assert_eq!(
            svm.program_cache.get_program_elf_bytes(&program),
            Some(OK_ELF.to_vec())
        );

        // Same slot, different bytes in the store: not reloaded (no per-call hashing).
        let res = step(1, ERR_ELF, &mut svm, &mut loaded);
        assert!(
            Mollusk::is_success(&res),
            "same slot must keep the cached program"
        );
        assert_eq!(
            svm.program_cache.get_program_elf_bytes(&program),
            Some(OK_ELF.to_vec())
        );

        // New deploy slot: reloaded.
        let res = step(2, ERR_ELF, &mut svm, &mut loaded);
        assert!(
            !Mollusk::is_success(&res),
            "slot change must load the new code"
        );
        assert_eq!(
            svm.program_cache.get_program_elf_bytes(&program),
            Some(ERR_ELF.to_vec())
        );

        // Unchanged slot again: stays.
        let res = step(2, OK_ELF, &mut svm, &mut loaded);
        assert!(!Mollusk::is_success(&res));
        assert_eq!(
            svm.program_cache.get_program_elf_bytes(&program),
            Some(ERR_ELF.to_vec())
        );
    }

    #[test]
    fn unchanged_program_is_not_reloaded_on_a_second_call() {
        let program = Pubkey::new_unique();
        let programdata = Pubkey::new_unique();
        let (program_acc, data_acc) = upgradeable(programdata, 9, OK_ELF);
        let mut store = HashMap::new();
        store.insert(program, program_acc);
        let mut elfs = HashMap::new();
        elfs.insert(programdata, data_acc);
        let mut svm = svm();
        let mut loaded = HashMap::new();

        let res = run(&store, &elfs, &mut svm, &mut loaded, program, 1_000_000).expect("executes");
        assert!(Mollusk::is_success(&res));
        assert!(loaded.contains_key(&program));

        // Plant a marker in the cache. A reload would overwrite it with OK_ELF.
        svm.add_program_with_loader_and_elf(&program, &bpf_loader_upgradeable::id(), ERR_ELF);
        let res = run(&store, &elfs, &mut svm, &mut loaded, program, 1_000_000).expect("executes");
        assert!(
            !Mollusk::is_success(&res),
            "the second call must run the cached (marker) code"
        );
        assert_eq!(
            svm.program_cache.get_program_elf_bytes(&program),
            Some(ERR_ELF.to_vec())
        );
    }

    #[test]
    fn cached_program_with_a_closed_programdata_is_an_error() {
        let program = Pubkey::new_unique();
        let programdata = Pubkey::new_unique();
        let (program_acc, data_acc) = upgradeable(programdata, 1, OK_ELF);
        let mut store = HashMap::new();
        store.insert(program, program_acc);
        let mut elfs = HashMap::new();
        elfs.insert(programdata, data_acc);
        let mut svm = svm();
        let mut loaded = HashMap::new();
        let res = run(&store, &elfs, &mut svm, &mut loaded, program, 1_000_000).expect("executes");
        assert!(Mollusk::is_success(&res));

        // The ProgramData account is closed on chain: its state is no longer ProgramData.
        let mut closed = HashMap::new();
        closed.insert(
            programdata,
            Account {
                lamports: 1,
                data: bincode::serialize(&UpgradeableLoaderState::Uninitialized).unwrap(),
                owner: bpf_loader_upgradeable::id(),
                executable: false,
                rent_epoch: 0,
            },
        );
        let err = run(&store, &closed, &mut svm, &mut loaded, program, 1_000_000)
            .expect_err("a closed program must not run from the cache");
        assert!(err.to_string().contains("closed"), "{err}");
    }

    #[test]
    fn cached_program_with_missing_programdata_is_an_error() {
        let program = Pubkey::new_unique();
        let programdata = Pubkey::new_unique();
        let (program_acc, data_acc) = upgradeable(programdata, 1, OK_ELF);
        let mut store = HashMap::new();
        store.insert(program, program_acc);
        let mut elfs = HashMap::new();
        elfs.insert(programdata, data_acc);
        let mut svm = svm();
        let mut loaded = HashMap::new();
        let res = run(&store, &elfs, &mut svm, &mut loaded, program, 1_000_000).expect("executes");
        assert!(Mollusk::is_success(&res));

        let no_elfs = HashMap::new();
        let err = run(&store, &no_elfs, &mut svm, &mut loaded, program, 1_000_000)
            .expect_err("a program without its ProgramData must not run from the cache");
        assert!(
            err.to_string().contains(&programdata.to_string()),
            "error must identify the ProgramData account: {err}"
        );
    }

    #[test]
    fn cached_native_loader_entry_is_skipped() {
        // The upgradeable loader is a builtin the SVM carries in its cache; a request
        // may list it as an executable account.
        let loader = bpf_loader_upgradeable::id();
        let program = Pubkey::new_unique();
        let mut store = HashMap::new();
        store.insert(program, loader_v2_account(OK_ELF));
        store.insert(
            loader,
            Account {
                lamports: 1,
                data: b"loader".to_vec(),
                owner: native_loader::id(),
                executable: true,
                rent_epoch: 0,
            },
        );
        let elfs = HashMap::new();
        let mut svm = svm();
        let mut loaded = HashMap::new();
        let ix = Instruction {
            program_id: program,
            accounts: vec![solana_program::instruction::AccountMeta::new_readonly(
                loader, false,
            )],
            data: vec![],
        };
        let res = Mollusk::new(store, &elfs)
            .expect("construct mollusk")
            .execute_pre_ix_on(
                &mut svm,
                &mut loaded,
                &mut None,
                &ix,
                None,
                Some(Clock::default()),
                1_000_000,
            )
            .expect("a cached native-loader entry is skipped, not loaded");
        assert!(Mollusk::is_success(&res), "{:?}", res.raw_result);
        assert!(!loaded.contains_key(&loader));
    }

    // The public method on the real thread-locals: it must not touch what the other
    // execute methods read, and they keep their budget.
    #[test]
    fn public_method_leaves_the_other_execute_methods_cache_and_budget_alone() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let looping = Pubkey::new_unique();
            let elfs = HashMap::new();
            let mut store_ok = HashMap::new();
            store_ok.insert(program, loader_v2_account(OK_ELF));
            store_ok.insert(looping, loader_v2_account(&loop_elf()));
            let mut store_err = store_ok.clone();
            store_err.insert(program, loader_v2_account(ERR_ELF));
            let clock = Some(Clock::default());
            let unbounded = u64::MAX / 1000;

            // Old path loads the OK program.
            let old = Mollusk::new(store_ok.clone(), &elfs).unwrap();
            let res = old
                .execute_with_sysvar_at(&call(program), None, clock.clone())
                .expect("executes");
            assert!(Mollusk::is_success(&res), "{:?}", res.raw_result);

            // Pre-instruction path, on a store where the program is the ERR program.
            let pre = Mollusk::new(store_err.clone(), &elfs).unwrap();
            let res = pre
                .execute_with_sysvar_at_cu_limit(&call(program), None, clock.clone(), 1_000_000)
                .expect("executes");
            assert!(!Mollusk::is_success(&res), "pre-ix path runs the new code");

            // The CU limit is enforced through the public method.
            let res = pre
                .execute_with_sysvar_at_cu_limit(&call(looping), None, clock.clone(), 1_000)
                .expect("executes");
            assert_eq!(
                res.raw_result,
                Err(InstructionError::ProgramFailedToComplete)
            );
            assert_eq!(res.compute_units_consumed, 1_000);

            // The old path's cache is untouched: it still runs the OK program, even on
            // a store that holds the ERR program, and has its own budget.
            let old = Mollusk::new(store_err, &elfs).unwrap();
            let res = old
                .execute_with_sysvar_at(&call(program), None, clock.clone())
                .expect("executes");
            assert!(
                Mollusk::is_success(&res),
                "the old path must keep its cached program"
            );
            CACHED_SVM.with(|c| {
                let svm = c.borrow();
                assert_eq!(svm.compute_budget.compute_unit_limit, unbounded);
                assert_eq!(
                    svm.program_cache.get_program_elf_bytes(&program),
                    Some(OK_ELF.to_vec())
                );
                assert_eq!(svm.program_cache.get_program_elf_bytes(&looping), None);
            });
            PRE_IX_SVM.with(|c| {
                let svm = c.borrow();
                assert_eq!(svm.compute_budget.compute_unit_limit, unbounded);
                assert_eq!(
                    svm.program_cache.get_program_elf_bytes(&program),
                    Some(ERR_ELF.to_vec())
                );
            });

            // And the pre-instruction path reloads when the code changes (length).
            let pre = Mollusk::new(store_ok, &elfs).unwrap();
            let res = pre
                .execute_with_sysvar_at_cu_limit(&call(program), None, clock, 1_000_000)
                .expect("executes");
            assert!(Mollusk::is_success(&res), "{:?}", res.raw_result);
        })
        .join()
        .expect("thread");
    }

    #[test]
    fn loader_v2_program_reloads_when_its_code_length_changes() {
        let program = Pubkey::new_unique();
        let elfs = HashMap::new();
        let mut svm = svm();
        let mut loaded = HashMap::new();

        let mut store = HashMap::new();
        store.insert(program, loader_v2_account(OK_ELF));
        let res = run(&store, &elfs, &mut svm, &mut loaded, program, 1_000_000).expect("executes");
        assert!(Mollusk::is_success(&res));

        store.insert(program, loader_v2_account(ERR_ELF));
        let res = run(&store, &elfs, &mut svm, &mut loaded, program, 1_000_000).expect("executes");
        assert!(!Mollusk::is_success(&res));
    }
}

#[cfg(test)]
mod epoch_refresh_tests {
    use super::*;

    const OK_ELF: &[u8] = include_bytes!("../tests/fixtures/sbpfv3_return_ok.so");
    const ERR_ELF: &[u8] = include_bytes!("../tests/fixtures/sbpfv3_return_err.so");
    const N: u64 = 900;

    fn rent(lamports_per_byte: u64) -> Rent {
        Rent {
            lamports_per_byte,
            ..Rent::default()
        }
    }

    fn set_rent(r: Rent) {
        TEST_RENT.with(|t| *t.borrow_mut() = Some(r));
    }

    fn clock(epoch: u64) -> Option<Clock> {
        Some(Clock {
            epoch,
            ..Clock::default()
        })
    }

    fn program_account(elf: &[u8]) -> Account {
        Account {
            lamports: 1,
            data: elf.to_vec(),
            owner: bpf_loader::id(),
            executable: true,
            rent_epoch: 0,
        }
    }

    fn call(program: Pubkey) -> Instruction {
        Instruction {
            program_id: program,
            accounts: vec![],
            data: vec![],
        }
    }

    fn store_of(program: Pubkey, elf: &[u8]) -> HashMap<Pubkey, Account> {
        HashMap::from([(program, program_account(elf))])
    }

    fn cached_rent() -> Rent {
        CACHED_SVM.with(|c| c.borrow().sysvars.rent.clone())
    }

    fn pre_ix_rent() -> Rent {
        PRE_IX_SVM.with(|c| c.borrow().sysvars.rent.clone())
    }

    fn cached_elf(program: &Pubkey) -> Option<Vec<u8>> {
        CACHED_SVM.with(|c| c.borrow().program_cache.get_program_elf_bytes(program))
    }

    fn run_cached(store: &HashMap<Pubkey, Account>, program: Pubkey, epoch: u64) -> bool {
        let elfs = HashMap::new();
        let res = Mollusk::new(store.clone(), &elfs)
            .unwrap()
            .execute_with_sysvar_at(&call(program), None, clock(epoch))
            .expect("executes");
        Mollusk::is_success(&res)
    }

    fn run_pre_ix(store: &HashMap<Pubkey, Account>, program: Pubkey, epoch: u64) -> bool {
        let elfs = HashMap::new();
        let res = Mollusk::new(store.clone(), &elfs)
            .unwrap()
            .execute_with_sysvar_at_cu_limit(&call(program), None, clock(epoch), 1_000_000)
            .expect("executes");
        Mollusk::is_success(&res)
    }

    #[test]
    fn rent_is_taken_at_the_epoch_change_only() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);
            set_rent(rent(11));
            assert!(run_cached(&store, program, N));
            assert_eq!(cached_rent(), rent(11));

            // Nothing new happens inside an epoch.
            set_rent(rent(77));
            assert!(run_cached(&store, program, N));
            assert_eq!(cached_rent(), rent(11), "same epoch keeps the rent");

            set_rent(rent(88));
            assert!(run_cached(&store, program, N + 1));
            assert_eq!(cached_rent(), rent(88), "the epoch change takes it");
        })
        .join()
        .expect("thread");
    }

    #[test]
    fn program_cache_is_kept_inside_an_epoch_and_dropped_at_the_next_one() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            assert!(run_cached(&store_of(program, OK_ELF), program, N));
            assert_eq!(cached_elf(&program), Some(OK_ELF.to_vec()));

            // Same epoch: the account set carries another ELF, the cached one runs.
            let changed = store_of(program, ERR_ELF);
            assert!(run_cached(&changed, program, N), "same epoch keeps X");
            assert_eq!(cached_elf(&program), Some(OK_ELF.to_vec()));

            // Next epoch: the new ELF is loaded and runs.
            assert!(!run_cached(&changed, program, N + 1), "new epoch runs Y");
            assert_eq!(cached_elf(&program), Some(ERR_ELF.to_vec()));
        })
        .join()
        .expect("thread");
    }

    #[test]
    fn a_step_back_in_epoch_keeps_the_cache_and_only_a_later_epoch_drops_it() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let ok = store_of(program, OK_ELF);
            let other = store_of(program, ERR_ELF);
            assert!(run_cached(&ok, program, N));
            assert!(run_cached(&ok, program, N + 1));
            assert_eq!(cached_elf(&program), Some(OK_ELF.to_vec()));

            // The registry can hand back the old epoch: the N+1 cache stays.
            assert!(run_cached(&other, program, N), "step back keeps X");
            assert_eq!(cached_elf(&program), Some(OK_ELF.to_vec()));
            // Forward to N+1 again is not a new epoch either.
            assert!(run_cached(&other, program, N + 1), "back to N+1 keeps X");
            assert_eq!(cached_elf(&program), Some(OK_ELF.to_vec()));

            // A later epoch drops it.
            assert!(!run_cached(&other, program, N + 2), "N+2 runs Y");
            assert_eq!(cached_elf(&program), Some(ERR_ELF.to_vec()));
        })
        .join()
        .expect("thread");
    }

    #[test]
    fn pre_ix_engine_takes_the_rent_at_the_epoch_change_only() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);
            set_rent(rent(11));
            assert!(run_pre_ix(&store, program, N));
            assert_eq!(pre_ix_rent(), rent(11));

            set_rent(rent(77));
            assert!(run_pre_ix(&store, program, N));
            assert_eq!(pre_ix_rent(), rent(11), "same epoch keeps the rent");

            set_rent(rent(88));
            assert!(run_pre_ix(&store, program, N + 1));
            assert_eq!(pre_ix_rent(), rent(88), "the epoch change takes it");
            // Its own reload-on-change keeps working after the refresh.
            assert!(!run_pre_ix(&store_of(program, ERR_ELF), program, N + 1));
        })
        .join()
        .expect("thread");
    }

    #[test]
    fn the_two_engines_refresh_independently() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);
            set_rent(rent(11));
            assert!(run_cached(&store, program, N));
            assert!(run_pre_ix(&store, program, N));

            set_rent(rent(77));
            assert!(run_pre_ix(&store, program, N + 1));
            assert_eq!(pre_ix_rent(), rent(77));
            assert_eq!(
                cached_rent(),
                rent(11),
                "the other engine has not run since"
            );

            assert!(run_cached(&store, program, N + 1));
            assert_eq!(cached_rent(), rent(77));
        })
        .join()
        .expect("thread");
    }

    #[test]
    fn a_failed_rent_read_is_an_error_and_the_next_call_retries() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);
            set_rent(rent(11));
            assert!(run_cached(&store, program, N));

            TEST_RENT.with(|t| *t.borrow_mut() = None);
            let elfs = HashMap::new();
            let err = Mollusk::new(store.clone(), &elfs)
                .unwrap()
                .execute_with_sysvar_at(&call(program), None, clock(N + 1))
                .expect_err("rent unavailable at an epoch change");
            assert!(err.to_string().contains("rent unavailable"), "{err}");
            assert_eq!(cached_rent(), rent(11));

            set_rent(rent(77));
            assert!(run_cached(&store, program, N + 1));
            assert_eq!(
                cached_rent(),
                rent(77),
                "the epoch was not recorded by the failed call"
            );
        })
        .join()
        .expect("thread");
    }

    fn set_stub_epoch(epoch: u64) {
        TEST_STUB_EPOCH.with(|e| *e.borrow_mut() = Some(epoch));
    }

    fn stub_reads() -> u32 {
        TEST_STUB_READS.with(|n| n.get())
    }

    // The sysvar registry is process-wide: a call can carry epoch N+1 while the stub
    // clock still says N (and Rent::get() may be an older fetch). The rent is taken,
    // but the epoch is recorded only once the stub clock is at the call's epoch.
    #[test]
    fn cached_engine_does_not_record_the_epoch_while_the_stub_clock_lags() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);
            set_rent(rent(11));
            assert!(run_cached(&store, program, N));
            assert_eq!(CACHED_EPOCH.with(|e| *e.borrow()), Some(N));

            set_stub_epoch(N);
            set_rent(rent(55));
            assert!(run_cached(&store, program, N + 1));
            assert_eq!(cached_rent(), rent(55), "the rent is refreshed");
            assert_eq!(CACHED_EPOCH.with(|e| *e.borrow()), Some(N), "not recorded");

            // The stub pair is at N+1 now: the next call refreshes again and records.
            set_stub_epoch(N + 1);
            set_rent(rent(88));
            assert!(run_cached(&store, program, N + 1));
            assert_eq!(cached_rent(), rent(88), "refreshed again");
            assert_eq!(CACHED_EPOCH.with(|e| *e.borrow()), Some(N + 1), "recorded");

            // Recorded: nothing new inside the epoch.
            set_rent(rent(99));
            assert!(run_cached(&store, program, N + 1));
            assert_eq!(cached_rent(), rent(88));
        })
        .join()
        .expect("thread");
    }

    #[test]
    fn pre_ix_engine_does_not_record_the_epoch_while_the_stub_clock_lags() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);
            set_rent(rent(11));
            assert!(run_pre_ix(&store, program, N));
            assert_eq!(PRE_IX_EPOCH.with(|e| *e.borrow()), Some(N));

            set_stub_epoch(N);
            set_rent(rent(55));
            assert!(run_pre_ix(&store, program, N + 1));
            assert_eq!(pre_ix_rent(), rent(55), "the rent is refreshed");
            assert_eq!(PRE_IX_EPOCH.with(|e| *e.borrow()), Some(N), "not recorded");

            set_stub_epoch(N + 1);
            set_rent(rent(88));
            assert!(run_pre_ix(&store, program, N + 1));
            assert_eq!(pre_ix_rent(), rent(88), "refreshed again");
            assert_eq!(PRE_IX_EPOCH.with(|e| *e.borrow()), Some(N + 1), "recorded");

            set_rent(rent(99));
            assert!(run_pre_ix(&store, program, N + 1));
            assert_eq!(pre_ix_rent(), rent(88));
        })
        .join()
        .expect("thread");
    }

    // A call inside the recorded epoch (or behind it) is one comparison: no stub reads.
    #[test]
    fn a_call_in_the_recorded_epoch_reads_no_stub() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);
            assert!(run_cached(&store, program, N + 1));
            assert!(run_pre_ix(&store, program, N + 1));

            let before = stub_reads();
            for epoch in [N + 1, N + 1, N] {
                assert!(run_cached(&store, program, epoch));
                assert!(run_pre_ix(&store, program, epoch));
            }
            assert_eq!(stub_reads(), before, "no rent or clock read");

            assert!(run_cached(&store, program, N + 2));
            assert!(stub_reads() > before, "an epoch change reads them");
        })
        .join()
        .expect("thread");
    }

    // The first call on a thread: the engine was built from rent A, the source then moved
    // to B before the call, whatever epoch the call carries.
    #[test]
    fn first_call_takes_the_source_rent() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);
            set_rent(rent(11));
            assert_eq!(cached_rent(), rent(11));
            assert_eq!(pre_ix_rent(), rent(11));

            set_rent(rent(77));
            assert!(run_cached(&store, program, N + 1));
            assert_eq!(cached_rent(), rent(77));
            assert!(run_pre_ix(&store, program, N + 1));
            assert_eq!(pre_ix_rent(), rent(77));
        })
        .join()
        .expect("thread");
    }

    // Inside an epoch the engine behaves as before: same results, same CU as a bare SVM.
    #[test]
    fn calls_in_the_same_epoch_match_the_bare_engine() {
        std::thread::spawn(|| {
            let program = Pubkey::new_unique();
            let store = store_of(program, OK_ELF);

            let mut bare = build_svm(current_rent().unwrap());
            bare.add_program_with_loader_and_elf(&program, &bpf_loader_upgradeable::id(), OK_ELF);
            let want =
                bare.process_instruction(&call(program), &[(program, store[&program].clone())]);

            let elfs = HashMap::new();
            let mollusk = Mollusk::new(store.clone(), &elfs).unwrap();
            for _ in 0..2 {
                let got = mollusk
                    .execute_with_sysvar_at(&call(program), None, clock(N))
                    .expect("executes");
                assert_eq!(got.raw_result, want.raw_result);
                assert_eq!(got.compute_units_consumed, want.compute_units_consumed);
                let got = mollusk
                    .execute_with_sysvar_at_cu_limit(&call(program), None, clock(N), 1_000_000)
                    .expect("executes");
                assert_eq!(got.raw_result, want.raw_result);
                assert_eq!(got.compute_units_consumed, want.compute_units_consumed);
            }
        })
        .join()
        .expect("thread");
    }

    // Timing check, not part of the normal run:
    // cargo test --release --lib epoch_check_cost -- --ignored --nocapture
    #[test]
    #[ignore]
    fn epoch_check_cost() {
        use std::{hint::black_box, time::Instant};
        let mut svm = build_svm(Rent::default());
        let mut seen = Some(N);
        let n = 20_000_000u64;
        let t = Instant::now();
        for _ in 0..n {
            refresh_on_epoch(&mut svm, &mut seen, black_box(N), true).unwrap();
        }
        let check_ns = t.elapsed().as_nanos() as f64 / n as f64;

        let program = Pubkey::new_unique();
        let store = store_of(program, OK_ELF);
        let elfs = HashMap::new();
        let mollusk = Mollusk::new(store, &elfs).unwrap();
        let ix = call(program);
        let calls = 20_000u64;
        let t = Instant::now();
        for _ in 0..calls {
            mollusk.execute_with_sysvar_at(&ix, None, clock(N)).unwrap();
        }
        let call_ns = t.elapsed().as_nanos() as f64 / calls as f64;
        println!("same-epoch check: {check_ns:.2} ns/call; whole call (trivial program): {call_ns:.0} ns/call");
    }
}
